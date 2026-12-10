"""Agent labels come from the display names the project's own events recorded, never from agent configs:
a renamed or deleted config must not relabel runs that already happened."""
from __future__ import annotations

from typing import Any, Callable


def _non_blank(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def agent_labeler(rows: list[dict], project_id: str) -> Callable[[Any, Any], str | None]:
    """`rows` must be in event order, so the latest name an agent's events recorded labels it."""
    names_by_id: dict[str, str] = {}
    for row in rows:
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        if data.get("agent_id") and _non_blank(data.get("agent_display_name")):
            names_by_id[str(data["agent_id"])] = data["agent_display_name"]
    suffix = f"@{project_id}"

    def label(agent_id: Any, name: Any = None) -> str | None:
        if not agent_id:
            return _non_blank(name)
        agent_id = str(agent_id)
        return _non_blank(name) or names_by_id.get(agent_id) or agent_id.removesuffix(suffix) or agent_id

    return label
