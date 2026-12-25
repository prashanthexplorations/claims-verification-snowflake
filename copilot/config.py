"""Settings read from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str | None = None, required: bool = False) -> str | None:
    value = os.environ.get(name, default)
    if required and not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def normalize_model(name: str) -> str:
    """Models are 'provider:model', e.g. 'google_genai:gemini-3.5-flash-lite' or
    'anthropic:claude-sonnet-5-5'. A bare name is treated as an Anthropic model."""
    return name if ":" in name else f"anthropic:{name}"


@dataclass(frozen=True)
class Settings:
    model: str
    judge_model: str
    sf_account: str
    sf_user: str
    sf_password: str | None
    sf_private_key_path: str | None
    sf_private_key_passphrase: str | None
    sf_warehouse: str
    sf_database: str
    search_service: str
    audit_log_path: str


def load_settings() -> Settings:
    return Settings(
        model=normalize_model(_env("COPILOT_MODEL", "anthropic:claude-sonnet-5-5")),
        judge_model=normalize_model(_env("COPILOT_JUDGE_MODEL", "anthropic:claude-sonnet-5-5")),
        sf_account=_env("SNOWFLAKE_ACCOUNT", required=True),
        sf_user=_env("SNOWFLAKE_USER", required=True),
        sf_password=_env("SNOWFLAKE_PASSWORD") or None,
        sf_private_key_path=_env("SNOWFLAKE_PRIVATE_KEY_PATH") or None,
        sf_private_key_passphrase=_env("SNOWFLAKE_PRIVATE_KEY_PASSPHRASE") or None,
        sf_warehouse=_env("SNOWFLAKE_WAREHOUSE", "CLAIMS_WH"),
        sf_database=_env("SNOWFLAKE_DATABASE", "CLAIMS_AI"),
        search_service=_env("CORTEX_SEARCH_SERVICE", "CLAIMS_AI.DOCS.POLICY_SEARCH"),
        audit_log_path=_env("AUDIT_LOG_PATH", "logs/audit.jsonl"),
    )
