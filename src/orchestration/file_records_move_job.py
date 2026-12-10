import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from orchestration.file_records_move import BUSY, SAVED, ProjectMove, move_project_files
from orchestration.file_records_move_queue import FileRecordsQueue

logger = logging.getLogger(__name__)

DONE = "done"
STAGES = "stages"
DEADLINE = "deadline"
SAVE_FAILED = "save_failed"
# Each project left unsaved keeps its sandbox running, holding memory users' sandboxes need;
# several in a row point at the sandbox server rather than at the projects.
MAX_UNSAVED_IN_A_ROW = 3


@dataclass(frozen=True)
class MovePlan:
    deadline: datetime
    stage_size: int
    stages: Optional[int] = None


@dataclass
class _Stage:
    number: int
    started_at: datetime
    tried: int = 0
    saved: List[Dict[str, Any]] = field(default_factory=list)
    failed: List[Dict[str, Any]] = field(default_factory=list)
    busy: List[str] = field(default_factory=list)
    moved: int = 0
    present: int = 0
    deleted_in_sandbox: int = 0
    unmovable: List[Dict[str, Any]] = field(default_factory=list)
    commit_failed: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, move: ProjectMove) -> None:
        self.tried += 1
        if move.state == BUSY:
            self.busy.append(move.project_id)
            return
        if move.state != SAVED:
            self.failed.append({"project_id": move.project_id, "error": move.error})
            return
        self.saved.append(
            {
                "project_id": move.project_id,
                "moved": move.moved,
                "present": move.present,
                "deleted_in_sandbox": move.deleted_in_sandbox,
            }
        )
        self.moved += move.moved
        self.present += move.present
        self.deleted_in_sandbox += move.deleted_in_sandbox
        self.unmovable += [{"project_id": move.project_id, **skipped} for skipped in move.unmovable]
        if move.commit_error:
            self.commit_failed.append({"project_id": move.project_id, "error": move.commit_error})


async def run_file_records_move(
    orchestrator,
    queue: FileRecordsQueue,
    walk: List[str],
    plan: MovePlan,
    *,
    now: Callable[[], datetime],
) -> None:
    """Never raises but on cancellation; a failure ends the run, and a new run continues
    from the progress kept in the database."""
    try:
        await _run(orchestrator, queue, walk, plan, now)
    except asyncio.CancelledError:
        logger.warning("[FILE_MOVE] scope=%s — run cancelled", queue.scope)
        raise
    except Exception:
        logger.exception("[FILE_MOVE] scope=%s — run stopped by a failure", queue.scope)


async def _run(
    orchestrator,
    queue: FileRecordsQueue,
    walk: List[str],
    plan: MovePlan,
    now: Callable[[], datetime],
) -> None:
    run_started_at = now()
    position = 0
    unsaved_in_a_row = 0
    stopped = None
    number = 0
    while stopped is None:
        number += 1
        stage = _Stage(number, now())
        while (
            stage.tried < plan.stage_size
            and position < len(walk)
            and now() < plan.deadline
            and unsaved_in_a_row < MAX_UNSAVED_IN_A_ROW
        ):
            move = await _move(orchestrator, walk[position])
            position += 1
            await queue.record(move, now())
            stage.add(move)
            if move.left_running:
                unsaved_in_a_row += 1
            elif move.state == SAVED:
                unsaved_in_a_row = 0
        stopped = _stop_reason(plan, number, position >= len(walk), unsaved_in_a_row, now())
        await _close(queue, stage, run_started_at, stopped, now)


def _stop_reason(
    plan: MovePlan, stage_number: int, walked: bool, unsaved_in_a_row: int, moment: datetime
) -> Optional[str]:
    if moment >= plan.deadline:
        return DEADLINE
    if unsaved_in_a_row >= MAX_UNSAVED_IN_A_ROW:
        return SAVE_FAILED
    if walked:
        return DONE
    if plan.stages is not None and stage_number >= plan.stages:
        return STAGES
    return None


async def _move(orchestrator, project_id: str) -> ProjectMove:
    try:
        move = await move_project_files(orchestrator, project_id)
    except Exception as exc:
        logger.exception(
            "[FILE_MOVE] project_id=%s — move failed; the project stays in the queue", project_id
        )
        move = ProjectMove(project_id, error=f"{type(exc).__name__}: {exc}")
    logger.info(
        "[FILE_MOVE] project_id=%s state=%s moved=%d present=%d deleted_in_sandbox=%d "
        "unmovable=%d error=%s commit_error=%s",
        project_id,
        move.state,
        move.moved,
        move.present,
        move.deleted_in_sandbox,
        len(move.unmovable),
        move.error,
        move.commit_error,
    )
    return move


async def _close(
    queue: FileRecordsQueue,
    stage: _Stage,
    run_started_at: datetime,
    stopped: Optional[str],
    now: Callable[[], datetime],
) -> None:
    scan = await queue.scan()
    report = {
        "run_started_at": run_started_at.isoformat(),
        "stage": stage.number,
        "started_at": stage.started_at.isoformat(),
        "finished_at": now().isoformat(),
        "saved": stage.saved,
        "failed": stage.failed,
        "busy": stage.busy,
        "files": {
            "moved": stage.moved,
            "present": stage.present,
            "deleted_in_sandbox": stage.deleted_in_sandbox,
            "unmovable": stage.unmovable,
        },
        "commit_failed": stage.commit_failed,
        "total": await queue.totals(),
        "remaining": scan.counts(),
        "without_project": scan.without_project,
        "stopped": stopped,
        "dropped": _dropped(scan) if stopped == DEADLINE else None,
    }
    await queue.add_report(report)
    logger.info(
        "[FILE_MOVE] scope=%s stage=%d saved=%d failed=%d busy=%d files_moved=%d "
        "files_present=%d files_deleted_in_sandbox=%d files_unmovable=%d "
        "remaining_projects=%d remaining_files=%d stopped=%s",
        queue.scope,
        stage.number,
        len(stage.saved),
        len(stage.failed),
        len(stage.busy),
        stage.moved,
        stage.present,
        stage.deleted_in_sandbox,
        len(stage.unmovable),
        report["remaining"]["projects"],
        report["remaining"]["files"],
        stopped,
    )


def _dropped(scan) -> Dict[str, Any]:
    return {**scan.counts(), "project_ids": [project_id for project_id, _ in scan.projects]}
