from __future__ import annotations

from typing import Any, Dict, Optional

METADATA_KEY = "mcp_annotations"
_BOOLEAN_HINTS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")


def listed_annotations(annotations: Any) -> Optional[Dict[str, bool]]:
    if hasattr(annotations, "model_dump"):
        annotations = annotations.model_dump()
    if not isinstance(annotations, dict):
        return None
    hints = {
        name: annotations[name]
        for name in _BOOLEAN_HINTS
        if isinstance(annotations.get(name), bool)
    }
    return hints or None


def declares_read_only(tool_config: Dict[str, Any]) -> bool:
    """MCP calls annotations untrusted hints; the server here is one the tenant
    registered, and the hint only decides whether a failed call may be retried."""
    metadata = tool_config.get("metadata")
    annotations = metadata.get(METADATA_KEY) if isinstance(metadata, dict) else None
    return isinstance(annotations, dict) and annotations.get("readOnlyHint") is True
