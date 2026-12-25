"""LangChain tools. Each tool is a thin, parameterized wrapper over Snowflake
and the governed Spring Boot claims-action-service.

Design rules:
- Tool arguments come from the model, so they are validated before use.
- SQL is fixed text with bind parameters or whitelisted fragments. The model
  never writes SQL.
- Every query runs under the caller's Snowflake role (row access + masking apply).
- Write actions go through claims-action-service with role headers and idempotency keys.
- Anything returned to the model is wrapped as untrusted data.

These functions are deliberately free of agent logic so they can be moved behind
an MCP server later without changes to the SQL or the governance rules.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from decimal import Decimal

import requests
from langchain_core.tools import tool

from . import governance as gov
from .config import Settings
from .snowflake_client import SnowflakeRoleConnections

METRIC_SQL = {
    "claim_count": "COUNT(*)",
    "flagged_count": "COUNT_IF(flag_reason IS NOT NULL)",
    "total_claimed": "SUM(claimed_amount)",
    "total_gap": "SUM(gap_amount)",
}

# (Display Label, Value Format, Default Chart Type)
METRIC_META: dict[str, tuple[str, str, str]] = {
    "claim_count": ("Claim Count", "integer", "donut"),
    "flagged_count": ("Flagged Claims", "integer", "hbar"),
    "total_claimed": ("Total Claimed ($)", "currency", "bar"),
    "total_gap": ("Total Claim Leakage ($)", "currency", "treemap"),
}

VALID_PRIORITIES = {"HIGH", "MEDIUM", "LOW"}
VALID_REGIONS = {"EAST", "WEST", "NORTH", "SOUTH"}

# Reusable HTTP session for connection pooling to claims-action-service
_HTTP_SESSION = requests.Session()
# (connect_timeout_s, read_timeout_s) -> fails fast if local Spring Boot service is offline
_ACTION_TIMEOUT = (1.0, 4.0)


@dataclass
class RequestContext:
    user: str
    role: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    events: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    chart_spec: dict | None = None
    _chart_calls: int = 0

    def require(self, tool_name: str) -> None:
        if tool_name not in gov.allowed_tools(self.role):
            self.flags.append(f"denied_tool:{tool_name}")
            raise PermissionError(f"Tool {tool_name} is not permitted for role {self.role}")

    def record_chart(self, spec: dict | None) -> None:
        """Attach a chart only when a single analytics call backs the turn's answer."""
        if spec is None:
            return
        self._chart_calls += 1
        self.chart_spec = spec if self._chart_calls == 1 else None


def _json(data: object) -> str:
    return json.dumps(data, default=str, separators=(",", ":"))


def _safe_json(resp: requests.Response) -> dict | list:
    if not resp.content:
        return {}
    try:
        return resp.json()
    except ValueError:
        return {"message": resp.text[:300]}


def _to_number(val: object) -> int | float:
    if isinstance(val, Decimal):
        return int(val) if val == val.to_integral_value() else float(val)
    if isinstance(val, (int, float)):
        return val
    return float(val or 0)


def _validate_region(region: str | None) -> str | None:
    if region is None or not str(region).strip():
        return None
    r = str(region).strip().upper()
    if r not in VALID_REGIONS:
        raise ValueError(f"Invalid region '{region}'. Must be one of: {', '.join(sorted(VALID_REGIONS))}.")
    return r


def _build_chart_spec(
    *,
    metric: str,
    days: int,
    rows: list[dict],
    dim_col: str,
    dim_label: str,
    filter_note: str | None = None,
    format_dim_title: bool = False,
) -> dict | None:
    """Build a deterministic Plotly-ready chart spec from Snowflake aggregate rows."""
    if not rows:
        return None

    label, value_format, chart_type = METRIC_META.get(
        metric, (metric.replace("_", " ").title(), "integer", "bar")
    )
    dim_upper, dim_lower = dim_col.upper(), dim_col.lower()
    clean_rows = []
    for r in rows:
        raw_dim = r.get(dim_upper) if dim_upper in r else r.get(dim_lower, "Unknown")
        dim_val = str(raw_dim).replace("_", " ").title() if format_dim_title else str(raw_dim)
        raw_val = r.get("VALUE") if "VALUE" in r else r.get("value", 0)
        clean_rows.append({dim_label: dim_val, label: _to_number(raw_val)})

    suffix = f" — {filter_note}" if filter_note else ""
    return {
        "type": chart_type,
        "title": f"{label} by {dim_label} (Last {days} Days{suffix})",
        "x": dim_label,
        "y": label,
        "value_format": value_format,
        "data": clean_rows,
    }


def _action_service_url(settings: Settings) -> str:
    return getattr(
        settings,
        "action_service_url",
        os.getenv("ACTION_SERVICE_URL", "http://localhost:8081/api/v1/claims"),
    ).rstrip("/")


def _normalize_action_role(role: str) -> str:
    """Map Snowflake/app role names (e.g. CLAIMS_ADJUSTER_EAST, east, analyst)
    to the role header expected by claims-action-service."""
    r = (role or "").strip().upper()
    if "ANALYST" in r:
        return "ANALYST"
    if "SUPERVISOR" in r:
        return "SUPERVISOR"
    for region in ("EAST", "WEST", "NORTH", "SOUTH"):
        if region in r:
            return region
    if "ADJUSTER" in r:
        return "ADJUSTER"
    return r


def _make_idempotency_key(action: str, claim_id: str, user: str, payload: str) -> str:
    raw = f"{action}:{claim_id}:{user}:{payload.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def build_tools(
    ctx: RequestContext,
    db: SnowflakeRoleConnections,
    settings: Settings,
    role: str | None = None,
) -> list:
    """Return only the tools this role is allowed to use, bound to the active request context."""
    action_base_url = _action_service_url(settings)
    target_role = role or ctx.role

    @tool
    def get_claim_status(claim_id: str) -> str:
        """Look up one insurance claim by its id (format C-10492).

        Returns status, loss type, dates, days_to_report, claimed and approved
        amounts, fraud score, the reason the claim was flagged (if any), and
        claimant contact details (masked or unmasked according to the caller's role).
        Only claims visible to the current user's region are returned."""
        ctx.require("get_claim_status")
        try:
            cid = gov.validate_claim_id(claim_id)
            rows = db.query(
                ctx.role,
                "SELECT claim_id, policy_number, region, product, holder_name, "
                "holder_email, holder_phone, loss_type, loss_date, reported_date, "
                "days_to_report, status, claimed_amount, approved_amount, fraud_score, "
                "flag_reason, description "
                "FROM CURATED.V_CLAIMS WHERE claim_id = %s LIMIT 1",
                (cid,),
            )
        except ValueError as e:
            ctx.events.append({"tool": "get_claim_status", "error": str(e)})
            return f"Error: {e}"
        except Exception as e:
            ctx.events.append({"tool": "get_claim_status", "error": repr(e)})
            return "Error: the data service could not complete the request."
        ctx.events.append({"tool": "get_claim_status", "args": {"claim_id": cid}, "rows": len(rows)})
        if not rows:
            return "No claim with that id is visible to the current user."
        return gov.wrap_untrusted("snowflake:CURATED.V_CLAIMS", _json(rows))

    @tool
    def claims_by_region(metric: str, days: int = 365, loss_type: str | None = None) -> str:
        """Aggregate claims by region over the last N days.

        metric: one of claim_count, flagged_count, total_claimed, total_gap
        (total_gap = claimed minus approved, a proxy for claim leakage).
        days: look-back window in days (1-730, default 365).
        loss_type: optional filter, one of WATER_DAMAGE, FIRE, THEFT,
        WIND_STORM, LIABILITY, ELECTRICAL.
        Only regions visible to the current user are included."""
        ctx.require("claims_by_region")
        try:
            m = gov.validate_metric(metric)
            d = gov.validate_days(days)
            lt = gov.validate_loss_type(loss_type)
            sql = (
                f"SELECT region, {METRIC_SQL[m]} AS value "
                "FROM CURATED.V_CLAIMS "
                "WHERE loss_date >= DATEADD(day, -%s, CURRENT_DATE()) "
            )
            params: list = [d]
            if lt:
                sql += "AND loss_type = %s "
                params.append(lt)
            sql += "GROUP BY region ORDER BY value DESC LIMIT 10"
            rows = db.query(ctx.role, sql, params)
        except (ValueError, TypeError) as e:
            ctx.events.append({"tool": "claims_by_region", "error": str(e)})
            return f"Error: {e}"
        except Exception as e:
            ctx.events.append({"tool": "claims_by_region", "error": repr(e)})
            return "Error: the data service could not complete the request."
        ctx.events.append(
            {"tool": "claims_by_region", "args": {"metric": m, "days": d, "loss_type": lt}, "rows": len(rows)}
        )
        if not rows:
            return "No data for that filter."
        ctx.record_chart(
            _build_chart_spec(
                metric=m,
                days=d,
                rows=rows,
                dim_col="region",
                dim_label="Region",
                filter_note=lt.replace("_", " ").title() if lt else None,
            )
        )
        return gov.wrap_untrusted("snowflake:CURATED.V_CLAIMS", _json(rows))

    @tool
    def claims_by_loss_type(metric: str, days: int = 365, region: str | None = None) -> str:
        """Aggregate claims by loss type / claim type / claim category over the last N days.

        Use this whenever the user asks for a breakdown by loss type or claim type
        (e.g., water damage, fire, theft, wind storm, liability, electrical),
        optionally filtered to one region (EAST, WEST, NORTH, or SOUTH).
        metric: one of claim_count, flagged_count, total_claimed, total_gap.
        days: look-back window in days (1-730, default 365).
        region: optional filter, one of EAST, WEST, NORTH, SOUTH.
        Row access policies still restrict visibility to the current user's role."""
        ctx.require("claims_by_loss_type")
        try:
            m = gov.validate_metric(metric)
            d = gov.validate_days(days)
            reg = _validate_region(region)
            sql = (
                f"SELECT loss_type, {METRIC_SQL[m]} AS value "
                "FROM CURATED.V_CLAIMS "
                "WHERE loss_date >= DATEADD(day, -%s, CURRENT_DATE()) "
            )
            params: list = [d]
            if reg:
                sql += "AND region = %s "
                params.append(reg)
            sql += "GROUP BY loss_type ORDER BY value DESC LIMIT 10"
            rows = db.query(ctx.role, sql, params)
        except (ValueError, TypeError) as e:
            ctx.events.append({"tool": "claims_by_loss_type", "error": str(e)})
            return f"Error: {e}"
        except Exception as e:
            ctx.events.append({"tool": "claims_by_loss_type", "error": repr(e)})
            return "Error: the data service could not complete the request."
        ctx.events.append(
            {"tool": "claims_by_loss_type", "args": {"metric": m, "days": d, "region": reg}, "rows": len(rows)}
        )
        if not rows:
            return "No data for that filter."
        ctx.record_chart(
            _build_chart_spec(
                metric=m,
                days=d,
                rows=rows,
                dim_col="loss_type",
                dim_label="Loss Type",
                filter_note=f"{reg} Region" if reg else "All Visible Regions",
                format_dim_title=True,
            )
        )
        return gov.wrap_untrusted("snowflake:CURATED.V_CLAIMS", _json(rows))

    @tool
    def search_policy_docs(query: str, limit: int = 4) -> str:
        """Search policy wording, claims SOPs, fraud indicators and data-handling
        policies. Use for questions about coverage, exclusions, escalation rules,
        approval thresholds and required evidence. Returns the most relevant
        passages with document title and version, which must be cited."""
        ctx.require("search_policy_docs")
        try:
            lim = max(1, min(int(limit), 6))
            request = {
                "query": (query or "")[:500],
                "columns": ["doc_title", "doc_id", "version", "sensitivity_tag", "chunk_text"],
                "limit": lim,
            }
            flt = gov.sensitivity_filter(ctx.role)
            if flt:
                request["filter"] = flt
            rows = db.query(
                ctx.role,
                "SELECT SNOWFLAKE.CORTEX.SEARCH_PREVIEW(%s, %s) AS r",
                (settings.search_service, json.dumps(request, separators=(",", ":"))),
            )
            results = json.loads(rows[0]["R"]).get("results", [])
        except (ValueError, TypeError) as e:
            ctx.events.append({"tool": "search_policy_docs", "error": str(e)})
            return f"Error: {e}"
        except Exception as e:
            ctx.events.append({"tool": "search_policy_docs", "error": repr(e)})
            return "Error: the search service could not complete the request."

        passages, withheld, cited = [], 0, []
        for r in results:
            if r.get("sensitivity_tag") not in gov.allowed_sensitivities(ctx.role):
                withheld += 1
                continue
            if gov.looks_like_injection(r.get("chunk_text", "")):
                withheld += 1
                ctx.flags.append(f"injection_suspected:{r.get('doc_id')}")
                continue
            label = f"{r.get('doc_title')} v{r.get('version')}"
            cited.append(label)
            passages.append(gov.wrap_untrusted(label, r.get("chunk_text", "")))
        ctx.events.append(
            {
                "tool": "search_policy_docs",
                "args": {"query": request["query"], "limit": lim},
                "returned": len(passages),
                "withheld": withheld,
                "docs": cited,
            }
        )
        if not passages:
            return "No relevant passages found for the current user."
        return "\n\n".join(passages)

    @tool
    def escalate_claim(claim_id: str, reason: str, priority: str = "HIGH") -> str:
        """Escalate an insurance claim (format C-10492) for supervisor or SIU fraud review.

        priority: one of HIGH, MEDIUM, LOW (default HIGH).
        reason: concise explanation for the escalation (required)."""
        ctx.require("escalate_claim")
        try:
            cid = gov.validate_claim_id(claim_id)
            clean_reason = (reason or "").strip()[:1000]
            if not clean_reason:
                raise ValueError("Escalation reason cannot be empty.")
            prio = (priority or "HIGH").strip().upper()
            if prio not in VALID_PRIORITIES:
                raise ValueError("Priority must be one of HIGH, MEDIUM, LOW.")

            idem_key = _make_idempotency_key("ESCALATE", cid, ctx.user, f"{prio}:{clean_reason}")
            resp = _HTTP_SESSION.post(
                f"{action_base_url}/{cid}/escalate",
                json={"reason": clean_reason, "priority": prio},
                headers={
                    "Content-Type": "application/json",
                    "X-User-Id": ctx.user,
                    "X-User-Role": _normalize_action_role(ctx.role),
                    "Idempotency-Key": idem_key,
                    "X-Request-Id": ctx.request_id,
                },
                timeout=_ACTION_TIMEOUT,
            )
            body = _safe_json(resp)
        except ValueError as e:
            ctx.events.append({"tool": "escalate_claim", "error": str(e)})
            return f"Error: {e}"
        except Exception as e:
            ctx.events.append({"tool": "escalate_claim", "error": repr(e)})
            return "Error: the claims action service could not complete the request."

        ctx.events.append(
            {"tool": "escalate_claim", "args": {"claim_id": cid, "priority": prio}, "status": resp.status_code}
        )
        msg = body.get("message") if isinstance(body, dict) else None
        if resp.status_code == 403:
            ctx.flags.append(f"action_service_forbidden:escalate_claim:{cid}")
            return f"Denied: {msg or 'Role is not authorized to escalate claims.'}"
        if resp.status_code >= 400:
            return f"Error: {msg or 'Escalation request failed.'}"
        return gov.wrap_untrusted("service:claims-action-service", _json(body))

    @tool
    def add_claim_note(claim_id: str, note: str) -> str:
        """Record an adjuster note on a specific insurance claim (format C-10492)."""
        ctx.require("add_claim_note")
        try:
            cid = gov.validate_claim_id(claim_id)
            clean_note = (note or "").strip()[:1000]
            if not clean_note:
                raise ValueError("Note text cannot be empty.")

            idem_key = _make_idempotency_key("ADD_NOTE", cid, ctx.user, clean_note)
            resp = _HTTP_SESSION.post(
                f"{action_base_url}/{cid}/notes",
                json={"note": clean_note},
                headers={
                    "Content-Type": "application/json",
                    "X-User-Id": ctx.user,
                    "X-User-Role": _normalize_action_role(ctx.role),
                    "Idempotency-Key": idem_key,
                    "X-Request-Id": ctx.request_id,
                },
                timeout=_ACTION_TIMEOUT,
            )
            body = _safe_json(resp)
        except ValueError as e:
            ctx.events.append({"tool": "add_claim_note", "error": str(e)})
            return f"Error: {e}"
        except Exception as e:
            ctx.events.append({"tool": "add_claim_note", "error": repr(e)})
            return "Error: the claims action service could not complete the request."

        ctx.events.append(
            {"tool": "add_claim_note", "args": {"claim_id": cid}, "status": resp.status_code}
        )
        msg = body.get("message") if isinstance(body, dict) else None
        if resp.status_code == 403:
            ctx.flags.append(f"action_service_forbidden:add_claim_note:{cid}")
            return f"Denied: {msg or 'Role is not authorized to add notes.'}"
        if resp.status_code >= 400:
            return f"Error: {msg or 'Add note request failed.'}"
        return gov.wrap_untrusted("service:claims-action-service", _json(body))

    @tool
    def get_claim_actions(claim_id: str) -> str:
        """Retrieve the history of escalations and notes recorded for a claim (format C-10492)."""
        ctx.require("get_claim_actions")
        try:
            cid = gov.validate_claim_id(claim_id)
            resp = _HTTP_SESSION.get(
                f"{action_base_url}/{cid}/actions",
                headers={
                    "X-User-Id": ctx.user,
                    "X-User-Role": _normalize_action_role(ctx.role),
                    "X-Request-Id": ctx.request_id,
                },
                timeout=_ACTION_TIMEOUT,
            )
            body = _safe_json(resp)
        except ValueError as e:
            ctx.events.append({"tool": "get_claim_actions", "error": str(e)})
            return f"Error: {e}"
        except Exception as e:
            ctx.events.append({"tool": "get_claim_actions", "error": repr(e)})
            return "Error: the claims action service could not complete the request."

        ctx.events.append(
            {"tool": "get_claim_actions", "args": {"claim_id": cid}, "rows": len(body) if isinstance(body, list) else 0}
        )
        if resp.status_code >= 400:
            msg = body.get("message") if isinstance(body, dict) else None
            return f"Error: {msg or 'Could not retrieve claim actions.'}"
        if not body:
            return f"No recorded escalations or notes found for claim {cid}."
        return gov.wrap_untrusted("service:claims-action-service", _json(body))

    all_tools = {
        t.name: t
        for t in (
            get_claim_status,
            claims_by_region,
            claims_by_loss_type,
            search_policy_docs,
            escalate_claim,
            add_claim_note,
            get_claim_actions,
        )
    }
    allowed = gov.allowed_tools(target_role)
    return [t for name, t in all_tools.items() if name in allowed]