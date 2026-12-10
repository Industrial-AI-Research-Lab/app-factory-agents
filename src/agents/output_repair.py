import logging

from schemas import EventSchema, TaskSchema
from storage.tool_value_store import ValueReferenceError

logger = logging.getLogger(__name__)


def output_repair_budget(task: dict) -> int:
    budget = task.get("max_output_repairs")
    if isinstance(budget, bool) or not isinstance(budget, int):
        return 0
    return max(budget, 0)


async def announce_output_repair(
    agent, task: dict, error: ValueReferenceError, attempt
):
    """Best-effort: a failed emit never stops the repair it reports."""
    if agent.event_emitter is None:
        return
    context = agent.shared_context
    try:
        await agent.event_emitter.emit(
            EventSchema.OUTPUT_REPAIR_STARTED,
            getattr(context, "run_id", None),
            {
                "project_id": getattr(context, "project_id", None),
                "task_id": TaskSchema.get_id(task),
                "code": error.code,
                "path": error.path,
                "attempt": attempt,
            },
        )
    except Exception as emit_error:
        logger.warning(
            "[SAVE_OUTPUT] task_id=%s — output repair event not emitted: %s",
            TaskSchema.get_id(task),
            emit_error,
        )
