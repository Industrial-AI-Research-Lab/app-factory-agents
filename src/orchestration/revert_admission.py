import inspect
from functools import wraps
from uuid import uuid4

from storage.project_slots import ProjectSlots
from storage.terminal_attempt import TerminalTransitionConflict


def reserve_revert_slot(method):
    signature = inspect.signature(method)

    @wraps(method)
    async def admitted(self, *args, **kwargs):
        if not inspect.iscoroutinefunction(
            getattr(self.storage, "begin_terminal_attempt", None)
        ):
            return await method(self, *args, **kwargs)
        arguments = signature.bind(self, *args, **kwargs).arguments
        project_id = arguments["project_id"]
        state = arguments["project_state"]
        run_id = state.get("run_id")
        if not run_id:
            active = await self.storage.get_active_run(project_id)
            run_id = (active or {}).get("run_id")
        if not run_id:
            raise TerminalTransitionConflict("Revert has no active run")
        run = await self.storage.get_run(run_id)
        if not run:
            raise TerminalTransitionConflict("Revert run is missing")
        expected = run.get("terminal_attempt_id")
        attempt = str(uuid4())
        slots = ProjectSlots(self.storage)
        kwargs["_reserved_attempt"] = attempt
        try:
            await slots.acquire(
                project_id, run_id, attempt, expected_attempt_id=expected
            )
            result = await method(self, *args, **kwargs)
            if result.get("status") != "ok":
                await slots.reconcile(project_id, run_id, attempt)
            return result
        except BaseException:
            await slots.reconcile(project_id, run_id, attempt)
            raise

    return admitted
