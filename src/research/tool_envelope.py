"""The shape every MCP result shares: an outer transport envelope whose
``data`` holds the tool's own ``{status, ...}`` body, or that body alone."""

from copy import deepcopy

MAX_CARD_ROWS = 50
SUCCESS_STATUSES = frozenset({None, "ok", "success", "partial"})


def result_body(value):
    if not isinstance(value, dict):
        return None
    data = value.get("data")
    return data if isinstance(data, dict) else value


def is_success(value):
    body = result_body(value)
    if body is None or value.get("status") not in SUCCESS_STATUSES:
        return False
    return body.get("status") in SUCCESS_STATUSES


def bounded_query_body(body):
    bounded = deepcopy(body)
    rows = bounded.get("rows")
    rows = rows if isinstance(rows, list) else []
    row_count = bounded.get("row_count")
    row_count = row_count if isinstance(row_count, int) else len(rows)
    refs = bounded.get("source_refs")
    bounded["rows"] = rows[:MAX_CARD_ROWS]
    bounded["row_count"] = row_count
    bounded["truncated"] = bool(bounded.get("truncated")) or row_count > MAX_CARD_ROWS
    if isinstance(refs, list):
        bounded["source_refs"] = refs[:MAX_CARD_ROWS]
    return bounded
