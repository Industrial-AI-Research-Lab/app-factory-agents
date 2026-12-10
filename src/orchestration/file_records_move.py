import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from orchestration.sandbox_lifecycle import project_sandbox_busy, project_sandbox_work
from sandbox.opensandbox.api import OpenSandboxError
from sandbox.opensandbox.config import snapshot_name
from sandbox.opensandbox.populate import populate, saved_files
from sandbox.opensandbox.session import (
    WORKDIR,
    OpenSandboxSession,
    expanded_by_execd,
    resolve_path,
)
from sandbox.opensandbox.workspace import (
    LIST_COMMITTED_PATHS,
    WORKSPACE_COMMAND_TIMEOUT_SECONDS,
    parse_committed_paths,
)
from utils.project_paths import workspace_path

logger = logging.getLogger(__name__)

SAVED = "saved"
BUSY = "busy"
FAILED = "failed"
COMMIT_LABEL = "files moved from file records"


@dataclass
class ProjectMove:
    project_id: str
    state: str = FAILED
    moved: int = 0
    present: int = 0
    deleted_in_sandbox: int = 0
    unmovable: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    commit_error: Optional[str] = None
    opened: bool = False
    left_running: bool = False


async def move_project_files(orchestrator, project_id: str) -> ProjectMove:
    manager = orchestrator.container_manager
    move = ProjectMove(project_id)
    files = await saved_files(manager.artifact_store, project_id)
    if not files:
        move.state = SAVED
        return move
    # Nothing may await between this check and entering the work below, or a user's work
    # could start in between and have files written under it.
    if project_sandbox_busy(orchestrator, project_id):
        move.state = BUSY
        return move
    name = snapshot_name(manager.settings, project_id)
    async with project_sandbox_work(orchestrator, project_id):
        before = await manager.api.newest_ready_snapshot(name)
        try:
            await _write_missing(manager, project_id, files, move)
        except OpenSandboxError as exc:
            move.error = str(exc)
        else:
            if move.moved:
                move.commit_error = await _commit(manager, project_id)
    if not move.opened:
        return move
    after = await manager.api.newest_ready_snapshot(name)
    saved = _snapshot_id(after) != _snapshot_id(before)
    move.left_running = not saved and not project_sandbox_busy(orchestrator, project_id)
    if move.error:
        return move
    if saved:
        move.state = SAVED
    elif move.left_running:
        move.error = "the sandbox was not saved"
    else:
        move.state = BUSY
    return move


async def _write_missing(manager, project_id: str, files, move: ProjectMove) -> None:
    observed = manager.containers.get(project_id)
    entry = await manager.get_or_create_container(project_id)
    session: Optional[OpenSandboxSession] = entry.get("client")
    if session is None:
        raise OpenSandboxError(entry.get("error") or "the sandbox did not open")
    move.opened = True
    if entry is not observed and entry.get("populated"):
        move.moved = entry.get("files_restored", 0)
        move.unmovable = list(entry.get("restore_skipped") or [])
        return
    missing = []
    for saved in files:
        if await _in_sandbox(manager.api, session.environment_id, saved["path"]):
            move.present += 1
        else:
            missing.append(saved)
    missing = await _not_deleted(session, missing, move)
    if not missing:
        return
    population = await populate(session, missing, _spilled_download(manager))
    move.moved = population.restored
    move.unmovable = population.skipped


async def _not_deleted(
    session: OpenSandboxSession, missing: List[Dict[str, Any]], move: ProjectMove
) -> List[Dict[str, Any]]:
    """Leaves out each missing file whose path a checkpoint held: the project deleted it."""
    if not any(_history_name(saved["path"]) for saved in missing):
        return missing
    committed = await _committed_paths(session)
    kept = []
    for saved in missing:
        if _history_name(saved["path"]) in committed:
            move.deleted_in_sandbox += 1
            logger.info(
                "[FILE_MOVE] project_id=%s path=%s — not written: missing from the sandbox, "
                "but a checkpoint held it, so the project deleted it",
                move.project_id,
                saved["path"],
            )
        else:
            kept.append(saved)
    return kept


async def _committed_paths(session: OpenSandboxSession) -> Set[str]:
    result = await session.execute_command(
        LIST_COMMITTED_PATHS, "/", timeout_seconds=WORKSPACE_COMMAND_TIMEOUT_SECONDS
    )
    if result.get("exit_code") != 0:
        raise OpenSandboxError(f"reading the checkpoint history failed: {result.get('stderr')}")
    return parse_committed_paths(str(result.get("stdout") or ""))


async def _commit(manager, project_id: str) -> Optional[str]:
    try:
        commit = await manager.checkpoint_workspace(project_id, COMMIT_LABEL)
    except OpenSandboxError as exc:
        return str(exc)
    return None if commit else "the commit failed; the backend log names the reason"


async def _in_sandbox(api, sandbox_id: str, path: str) -> bool:
    target = _sandbox_target(path)
    return target is not None and await api.file_infos(sandbox_id, [target]) is not None


def _history_name(path: str) -> Optional[str]:
    """None for a path no checkpoint can hold, or for a name whose presence is never checked."""
    target = _sandbox_target(path)
    if target is None or not target.startswith(f"{WORKDIR}/"):
        return None
    return target[len(WORKDIR) + 1 :]


def _sandbox_target(path: str) -> Optional[str]:
    try:
        target = resolve_path(workspace_path(path))
    except ValueError:
        return None
    return None if expanded_by_execd(target) else target


def _spilled_download(manager):
    storage = getattr(manager.artifact_store, "storage", None)

    async def download(session: OpenSandboxSession, saved: Dict[str, Any]) -> Optional[str]:
        return await manager.download_spilled_file(
            saved["path"], saved["archive_ref_id"], storage, session
        )

    return download


def _snapshot_id(snapshot: Optional[Dict[str, Any]]) -> Optional[str]:
    return str(snapshot["id"]) if snapshot else None
