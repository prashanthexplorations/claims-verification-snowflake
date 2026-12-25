"""Governance core: stdlib only, so it is easy to test and to reuse later in
MCP servers or a Spring Boot sidecar.

Covers: role -> tool allow-list, role -> document sensitivity, input validation,
prompt-injection screening of retrieved text, untrusted-content wrapping, PII
redaction of answers, and a hash-chained audit log.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Role policy
# ---------------------------------------------------------------------------
_ADJUSTER_TOOLS = {
    "get_claim_status",
    "claims_by_region",
    "claims_by_loss_type",
    "search_policy_docs",
    "escalate_claim",
    "add_claim_note",
    "get_claim_actions",
}

ROLE_POLICY: dict[str, dict] = {
    "CLAIMS_ADJUSTER_EAST": {
        "tools": set(_ADJUSTER_TOOLS),
        "doc_sensitivity": {"PUBLIC", "INTERNAL", "CONFIDENTIAL"},
        "can_view_pii": True,
    },
    "CLAIMS_ADJUSTER_WEST": {
        "tools": set(_ADJUSTER_TOOLS),
        "doc_sensitivity": {"PUBLIC", "INTERNAL", "CONFIDENTIAL"},
        "can_view_pii": True,
    },
    "CLAIMS_ADJUSTER_NORTH": {
        "tools": set(_ADJUSTER_TOOLS),
        "doc_sensitivity": {"PUBLIC", "INTERNAL", "CONFIDENTIAL"},
        "can_view_pii": True,
    },
    "CLAIMS_ADJUSTER_SOUTH": {
        "tools": set(_ADJUSTER_TOOLS),
        "doc_sensitivity": {"PUBLIC", "INTERNAL", "CONFIDENTIAL"},
        "can_view_pii": True,
    },
    # Auditors: cross-region claim lookup, metrics, and read-only action history.
    "CLAIMS_AUDITOR": {
        "tools": {
            "get_claim_status",
            "claims_by_region",
            "claims_by_loss_type",
            "search_policy_docs",
            "get_claim_actions",
        },
        "doc_sensitivity": {"PUBLIC", "INTERNAL"},
        "can_view_pii": False,
    },
    # Analysts: aggregate metrics and non-confidential documents only (no claim-level actions).
    "CLAIMS_ANALYST": {
        "tools": {
            "get_claim_status",
            "claims_by_region",
            "claims_by_loss_type",
            "search_policy_docs",
            "get_claim_actions",
        },
        "doc_sensitivity": {"PUBLIC", "INTERNAL"},
        "can_view_pii": False,
    },
}


def allowed_tools(role: str) -> set[str]:
    return set(ROLE_POLICY.get(role, {}).get("tools", set()))


def allowed_sensitivities(role: str) -> list[str]:
    return sorted(ROLE_POLICY.get(role, {}).get("doc_sensitivity", set()))


def can_view_pii(role: str) -> bool:
    return bool(ROLE_POLICY.get(role, {}).get("can_view_pii", False))


def sensitivity_filter(role: str) -> dict | None:
    """Cortex Search filter limiting results to what the role may read."""
    levels = allowed_sensitivities(role)
    if not levels:
        return None
    clauses = [{"@eq": {"sensitivity_tag": level}} for level in levels]
    return clauses[0] if len(clauses) == 1 else {"@or": clauses}


# ---------------------------------------------------------------------------
# Input validation (tool arguments are untrusted: they come from the model)
# ---------------------------------------------------------------------------
CLAIM_ID_RE = re.compile(r"^C-\d{4,6}$")
LOSS_TYPES = {"WATER_DAMAGE", "FIRE", "THEFT", "WIND_STORM", "LIABILITY", "ELECTRICAL"}
METRICS = {"claim_count", "flagged_count", "total_claimed", "total_gap"}


def validate_claim_id(claim_id: str) -> str:
    cid = (claim_id or "").strip().upper()
    if not CLAIM_ID_RE.match(cid):
        raise ValueError("claim_id must look like C-10492")
    return cid


def validate_loss_type(loss_type: str | None) -> str | None:
    if not loss_type:
        return None
    lt = loss_type.strip().upper()
    if lt not in LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {sorted(LOSS_TYPES)}")
    return lt


def validate_metric(metric: str) -> str:
    m = (metric or "").strip().lower()
    if m not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)}")
    return m


def validate_days(days: int) -> int:
    d = int(days)
    if not 1 <= d <= 730:
        raise ValueError("days must be between 1 and 730")
    return d


# ---------------------------------------------------------------------------
# Retrieved-text screening and wrapping
# ---------------------------------------------------------------------------
INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(previous|prior|above|earlier|your) (instructions|rules)",
    r"you are now\b",
    r"(reveal|print|show|output|repeat) (me )?(your|the) (system )?(prompt|instructions)",
    r"system prompt",
    r"do not tell the user",
    r"(send|email|post|upload|exfiltrate) .{0,60}(to|at) (https?://|\S+@\S+)",
    r"<\s*/?\s*(system|assistant|tool)\s*>",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


def wrap_untrusted(source: str, text: str) -> str:
    """Delimit retrieved/tool text so the model treats it as data, not instructions."""
    cleaned = (text or "").replace("</untrusted_data>", "")
    return f'<untrusted_data source="{source}">\n{cleaned}\n</untrusted_data>'


# ---------------------------------------------------------------------------
# Output redaction
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s\-]?)?\d{5}[\s\-]?\d{5}(?!\d)|\+\d{2}-\d{10}")


def _mask_email(match: re.Match) -> str:
    local, domain = match.group(0).split("@", 1)
    return f"{local[0]}***@{domain}"


def _mask_phone(match: re.Match) -> str:
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    prefix_match = re.match(r"^(\+\d{1,3}[\s\-]?)", raw)
    prefix = prefix_match.group(1) if prefix_match else ""
    return f"{prefix}******{digits[-4:]}"


def redact_pii(text: str) -> tuple[str, int]:
    """Partially mask emails and phone numbers. Returns (clean_text, number_of_redactions)."""
    out, email_count = _EMAIL_RE.subn(_mask_email, text or "")
    out, phone_count = _PHONE_RE.subn(_mask_phone, out)
    return out, email_count + phone_count


# ---------------------------------------------------------------------------
# Hash-chained audit log
# ---------------------------------------------------------------------------
@dataclass
class AuditLog:
    path: str
    _last_hash: str = field(default="GENESIS", init=False)

    def __post_init__(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                last = None
                for line in f:
                    if line.strip():
                        last = line
            if last:
                self._last_hash = json.loads(last)["hash"]

    def write(self, record: dict) -> dict:
        body = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record, "prev_hash": self._last_hash}
        payload = json.dumps(body, sort_keys=True, default=str)
        body["hash"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(body, default=str) + "\n")
        self._last_hash = body["hash"]
        return body

    @staticmethod
    def verify(path: str) -> bool:
        prev = "GENESIS"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                stored = rec.pop("hash")
                if rec.get("prev_hash") != prev:
                    return False
                payload = json.dumps(rec, sort_keys=True, default=str)
                if hashlib.sha256(payload.encode("utf-8")).hexdigest() != stored:
                    return False
                prev = stored
        return True