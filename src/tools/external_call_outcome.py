import logging
import time
from typing import Any, Dict, Optional

from telemetry.tool_call_logs import include_tool_call_message_id

logger = logging.getLogger(__name__)
logger.addFilter(include_tool_call_message_id)


def _error_code(source: Any) -> Optional[str]:
    if not isinstance(source, dict):
        return None
    error = source.get("error")
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        return error["code"]
    code = source.get("code")
    return code if isinstance(code, str) else None


def _elapsed_ms(monotonic_start: float) -> int:
    return int((time.monotonic() - monotonic_start) * 1000)


def call_outcome(result: Dict[str, Any]) -> Dict[str, Any]:
    """`error` when the transport failed or the tool answered with an error
    body; the envelope reports success for the latter, so both are read."""
    body = result.get("data")
    failed = result.get("status") == "error" or (
        isinstance(body, dict) and body.get("status") == "error"
    )
    if not failed:
        return {"status": "ok", "code": None}
    reason = result.get("reason")
    code = _error_code(body) or _error_code(result)
    return {
        "status": "error",
        "code": code or (reason if isinstance(reason, str) else None),
    }


def log_completed_call(
    result: Any, project_id: str, tool_id: str, monotonic_start: float
) -> None:
    duration_ms = _elapsed_ms(monotonic_start)
    if not isinstance(result, dict):
        logger.warning(
            "[EXTERNAL_MCP] project=%s tool=%s duration_ms=%d — call completed with"
            " a non-object result (%s); outcome not recorded",
            project_id,
            tool_id,
            duration_ms,
            type(result).__name__,
        )
        return
    outcome = call_outcome(result)
    logger.info(
        "[EXTERNAL_MCP] project=%s tool=%s — call completed status=%s code=%s"
        " duration_ms=%d",
        project_id,
        tool_id,
        outcome["status"],
        outcome["code"] or "-",
        duration_ms,
    )


def log_raised_call(
    project_id: str, tool_id: str, monotonic_start: float, error: BaseException
) -> None:
    logger.warning(
        "[EXTERNAL_MCP] project=%s tool=%s — call completed status=error code=%s"
        " duration_ms=%d",
        project_id,
        tool_id,
        type(error).__name__,
        _elapsed_ms(monotonic_start),
    )
