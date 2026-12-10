"""Bounds the workflow-definition schema, the save-time route and the run-time
code all read, so a value accepted at save time is the value the engine
enforces. Map settings are (low, high, default); the rest are (low, high)."""

REJECT_RETRY_BOUNDS = (0, 10)
MAP_BOUNDS = {
    "batch_size": (1, 50, 1),
    "concurrency": (1, 16, 4),
    "max_item_attempts": (1, 5, 2),
}
MAX_TOOL_FAILURES_BOUNDS = (1, 10)
MAX_OUTPUT_REPAIRS_BOUNDS = (0, 5)
