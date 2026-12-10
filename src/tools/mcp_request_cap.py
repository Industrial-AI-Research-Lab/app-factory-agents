from typing import Any, Dict, Optional, Sequence

REQUEST_CAP_FIELD = "max_request_bytes"

_REDUCE = (
    "Reduce the request: filter at the source (object, zone or buffer type), keep only "
    "the objects in the area of the question, keep only the id and the attributes the "
    "check uses, use centre points where the check allows, or split the request into "
    "parts that each fit and send each in its own call. If the check needs the whole "
    "layer at once, report that it cannot run at this scale; do not send a sample."
)


def request_cap_bytes(runtime: Any) -> Optional[int]:
    """The server's request limit from a tool's ``metadata.external_mcp``, or None
    when the server has none: AppFactory has no limit of its own."""
    value = runtime.get(REQUEST_CAP_FIELD) if isinstance(runtime, dict) else None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def request_too_large(
    *,
    tool: Any,
    request_bytes: Optional[int],
    limit_bytes: Optional[int],
    files: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """The refusal the agent gets: ``limit_bytes`` None means the server itself
    answered 413; ``request_bytes`` None means a file alone was over the limit,
    so AppFactory refused before reading it."""
    if limit_bytes is None:
        source, lead = "server_413", "Refused by the server as too large."
    else:
        source, lead = "server_settings", "Not sent: the request is over the server's limit."
    result: Dict[str, Any] = {
        "status": "error",
        "error": lead,
        "error_type": "request_too_large",
        "tool": tool,
        "request_bytes": request_bytes,
        "limit_bytes": limit_bytes,
        "limit_source": source,
    }
    note = f"{lead} {_REDUCE}"
    if files:
        result["files"] = list(files)
        note += " A file counts as the compact JSON sent for it; write files with jq -c."
    result["note"] = note
    return result
