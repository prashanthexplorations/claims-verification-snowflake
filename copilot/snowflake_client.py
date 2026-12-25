"""One Snowflake connection per app role (identity passthrough).

The agent never uses an admin role. Each end user is mapped to one of the
CLAIMS_* roles and every query runs under that role, so the row access and
masking policies defined in 03_governance.sql apply automatically.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Callable, TypeVar

import snowflake.connector

from .config import Settings

logger = logging.getLogger(__name__)

# Role names the app may use. Anything else is refused.
APP_ROLES = (
    "CLAIMS_ADJUSTER_EAST",
    "CLAIMS_ADJUSTER_WEST",
    "CLAIMS_ADJUSTER_NORTH",
    "CLAIMS_ADJUSTER_SOUTH",
    "CLAIMS_ANALYST",
    "CLAIMS_AUDITOR",
)

# Snowflake error codes indicating an expired token/session that requires a fresh login.
_RECONNECT_ERRNOS = {250001, 390111, 390114}

T = TypeVar("T")


def _is_session_expired(exc: Exception) -> bool:
    errno = getattr(exc, "errno", None)
    if errno in _RECONNECT_ERRNOS:
        return True
    msg = str(exc).lower()
    return (
        "250001" in msg
        or "390114" in msg
        or "390111" in msg
        or "master token" in msg
        or "session no longer exists" in msg
        or "authentication token has expired" in msg
    )


class SnowflakeRoleConnections:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._conns: dict[str, Any] = {}
        self._query_tags: dict[str, str] = {}
        self._lock = threading.Lock()

    def _connect(self, role: str):
        s = self._settings
        tag = self._query_tags.get(role, "claims_copilot")
        params: dict[str, Any] = dict(
            account=s.sf_account,
            user=s.sf_user,
            warehouse=s.sf_warehouse,
            database=s.sf_database,
            role=role,
            client_session_keep_alive=True,
            client_prefetch_threads=4,
            session_parameters={"QUERY_TAG": tag},
        )
        if s.sf_private_key_path:
            params["private_key_file"] = s.sf_private_key_path
            if s.sf_private_key_passphrase:
                params["private_key_file_pwd"] = s.sf_private_key_passphrase
        elif s.sf_password:
            params["password"] = s.sf_password
        else:
            raise RuntimeError("Set SNOWFLAKE_PASSWORD or SNOWFLAKE_PRIVATE_KEY_PATH")
        return snowflake.connector.connect(**params)

    def _evict(self, role: str) -> None:
        with self._lock:
            conn = self._conns.pop(role, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def get(self, role: str):
        if role not in APP_ROLES:
            raise PermissionError(f"Role {role!r} is not an allowed application role")
        with self._lock:
            conn = self._conns.get(role)
            if conn is None or conn.is_closed():
                t0 = time.perf_counter()
                conn = self._connect(role)
                self._conns[role] = conn
                logger.info("[SF_CONNECT] role=%s elapsed=%.2fs", role, time.perf_counter() - t0)
            return conn

    def _run_with_reconnect(self, role: str, fn: Callable[[Any], T]) -> T:
        for attempt in range(2):
            conn = self.get(role)
            try:
                return fn(conn)
            except snowflake.connector.errors.Error as exc:
                if attempt == 0 and _is_session_expired(exc):
                    logger.warning("[SF_RECONNECT] Session expired for role=%s; reconnecting", role)
                    self._evict(role)
                    continue
                raise

    def set_query_tag(self, role: str, request_id: str) -> None:
        """Store request correlation tag in memory (injected as SQL comment with 0 round-trips)."""
        safe = re.sub(r"[^A-Za-z0-9_:\-]", "", request_id)[:80]
        self._query_tags[role] = f"claims_copilot:{safe}"

    def query(self, role: str, sql: str, params: tuple | list | None = None) -> list[dict]:
        tag = self._query_tags.get(role, "claims_copilot")
        tagged_sql = f"/* {tag} */ {sql}"
        t0 = time.perf_counter()

        def _op(conn: Any) -> list[dict]:
            cur = conn.cursor(snowflake.connector.DictCursor)
            try:
                cur.execute(tagged_sql, params)
                return cur.fetchall()
            finally:
                cur.close()

        rows = self._run_with_reconnect(role, _op)
        logger.info(
            "[SF_QUERY] role=%s rows=%d elapsed=%.2fs sql=%s",
            role,
            len(rows),
            time.perf_counter() - t0,
            " ".join(sql.split())[:90],
        )
        return rows

    def close(self) -> None:
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
            self._query_tags.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass