import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict

from schemas.event_schema import EventSchema


logger = logging.getLogger(__name__)

_CHANGE_EVENTS = {"opened": EventSchema.SANDBOX_OPENED, "closed": EventSchema.SANDBOX_CLOSED}


def sandbox_change_events(event_emitter):
    async def tell(project_id: str, change: str, details: Dict[str, Any]) -> None:
        await event_emitter.emit(_CHANGE_EVENTS[change], None, {"project_id": project_id, **details})

    return tell


def project_sandbox_busy(orchestrator, project_id: str) -> bool:
    return (
        project_id in orchestrator._sandbox_work_counts
        or project_id in orchestrator._sandbox_close_tasks
    )


@asynccontextmanager
async def project_sandbox_work(orchestrator, project_id: str, *, wait_for_close: bool = True):
    manager = getattr(orchestrator, "container_manager", None)
    if manager is None or not manager.enabled:
        yield
        return

    active = orchestrator._sandbox_work_counts
    closing = orchestrator._sandbox_close_tasks
    while project_id in closing:
        await asyncio.shield(closing[project_id])
    active[project_id] = active.get(project_id, 0) + 1
    try:
        yield
    finally:
        active[project_id] -= 1
        if active[project_id] == 0:
            del active[project_id]

            async def finish():
                try:
                    entry = manager.containers.get(project_id) or {}
                    # An OpenSandbox move outlives the call that started it, so the
                    # sandbox it moves into can need closing with no session open on it.
                    moved = project_id in getattr(manager, "moves", ())
                    if entry.get("client") is None and not moved:
                        return
                    await manager.cleanup_container(project_id)
                except Exception:
                    logger.exception(
                        "[SANDBOX] project_id=%s idle cleanup failed", project_id
                    )
                finally:
                    closing.pop(project_id, None)

            closing[project_id] = asyncio.create_task(
                finish(), name=f"sandbox-close-{project_id}"
            )
            if wait_for_close:
                await asyncio.shield(closing[project_id])


@asynccontextmanager
async def decision_sandbox_work(orchestrator, approval_id: str):
    """Holds the card's project sandbox open for a decision and yields the live
    project state, or None when the card is unknown here or its project is not
    loaded. The decision's revert point can open the sandbox."""
    approval = orchestrator.approvals.get_pending(approval_id)
    project_id = approval.get("project_id") if approval else None
    if not project_id:
        yield None
        return
    async with project_sandbox_work(orchestrator, project_id, wait_for_close=False):
        yield orchestrator.active_projects.get(project_id)
