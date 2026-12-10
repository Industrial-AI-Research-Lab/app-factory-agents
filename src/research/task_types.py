from typing import Any

from schemas import TaskSchema


def current_task_type(agent: Any) -> str | None:
    task = getattr(agent, "current_task", None)
    return TaskSchema.get_type(task) if isinstance(task, dict) else None


def current_map_item(agent: Any) -> Any:
    task = getattr(agent, "current_task", None)
    context = task.get("context") if isinstance(task, dict) else None
    return context.get("map_item") if isinstance(context, dict) else None
