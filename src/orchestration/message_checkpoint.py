import logging
from typing import Any, Dict

from orchestration.sandbox_lifecycle import project_sandbox_work

logger = logging.getLogger(__name__)


async def checkpoint_message(orchestrator, project_id: str, message: Dict[str, Any]) -> None:
    """Takes the revert point of a sent chat message, whatever it turns out to ask for.
    Never raises: the message is routed with or without its point."""
    run_id = message.get("run_id")
    if orchestrator is None or not run_id:
        return
    project = orchestrator.active_projects.get(project_id) or {}
    try:
        async with project_sandbox_work(orchestrator, project_id, wait_for_close=False):
            await orchestrator.snapshot_manager.checkpoint_action(
                project_id,
                run_id=run_id,
                action="message",
                label="User message",
                phase=project.get("current_phase") or None,
                input_prefill=message.get("content") or "",
                shared_context=project.get("shared_context"),
                message=message,
            )
    except Exception:
        logger.exception(
            "[SNAPSHOT] project_id=%s message_id=%s — revert point not saved",
            project_id,
            message.get("id"),
        )
