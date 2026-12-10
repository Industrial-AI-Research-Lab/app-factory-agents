"""
Snapshot Manager

DEPRECATED (State Simplification 2.4.5):
This module is being phased out in favor of:
- Messages (unified append-only log with atomic sequences)
- file_artifacts with checkpoint_sequence markers

New code should use:
- MessageStore for conversation/state tracking
- ArtifactStore.save_file() (stamps checkpoint_sequence on content changes)
- ArtifactStore.restore_files_to_checkpoint() for revert

This module is kept for backward compatibility with existing snapshots.

Original purpose:
Creates and restores project snapshots (SharedContext + repo commit),
and coordinates environment reset/recreate during revert.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Dict, Any, Optional, List

from context.shared_context import SharedContext
from orchestration.approval_versions import version_number
from sandbox.opensandbox.workspace import run_branch
from sandbox.session import CheckpointNotInSandbox
from schemas import EventSchema


logger = logging.getLogger(__name__)

MAX_SAVED_TASK_CHANGES = 200
CARD_DECISIONS = ("approve", "reject")


def _log_lost_commit(project_id: str, snap_type: str, label: str, *, raised: bool) -> None:
    (logger.exception if raised else logger.warning)(
        "[SNAPSHOT] checkpoint failed project_id=%s snap_type=%s label=%r — "
        "a revert to this point will not restore files",
        project_id,
        snap_type,
        label,
    )


def _action_step(
    action: str, run: Dict[str, Any], approval_id: Optional[str], gate_node_id: Optional[str]
) -> Optional[Dict[str, Any]]:
    if action == "first_prompt" or run.get("run_status") == "completed":
        return None
    current = run.get("current_step") or {}
    if approval_id and gate_node_id:
        attempt = current.get("attempt") if current.get("node_id") == gate_node_id else None
        return {"node_id": gate_node_id, "attempt": attempt, "approval_id": approval_id}
    if not current.get("node_id"):
        return None
    return {key: current.get(key) for key in ("node_id", "attempt", "approval_id")}


class SnapshotManager:
    def __init__(self, storage, container_manager, event_emitter, message_store=None):
        self.storage = storage
        self.container_manager = container_manager
        self.event_emitter = event_emitter
        self.message_store = message_store

    async def create_snapshot(
        self,
        project_id: str,
        shared_context: SharedContext,
        *,
        snap_type: str,
        label: Optional[str] = None,
        phase: Optional[str] = None,
        event_id: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        # Capture the checkpoint moment BEFORE the git commit below, which can
        # take tens of seconds. created_at (stamped at save time, after the
        # commit) would otherwise sit past any user message typed during the
        # commit, inflating the revert anchor past this checkpoint. Read via
        # snapshot_anchor.snapshot_boundary.
        checkpoint_at = datetime.now(timezone.utc).isoformat()
        # Export state
        state = shared_context.export_state()
        # Record current repo commit if available
        git_commit = None
        try:
            git_commit = await self.container_manager.checkpoint_workspace(
                project_id, label or snap_type
            )
        except Exception:
            _log_lost_commit(project_id, snap_type, label or snap_type, raised=True)
            git_commit = None
        else:
            if git_commit is None:
                _log_lost_commit(project_id, snap_type, label or snap_type, raised=False)
        run_id = getattr(shared_context, "run_id", None)
        meta = dict(meta or {})
        meta.setdefault("checkpoint_at", checkpoint_at)
        if (
            snap_type == "task_completed"
            and event_id
            and git_commit
        ):
            try:
                starts = await self.storage.list_snapshots(project_id, limit=500)
                start = next((s for s in starts if (
                    s.get("type") == "task_start"
                    and s.get("event_id") == event_id
                    and s.get("run_id") == run_id
                    and s.get("git_commit")
                )), None)
                if start is not None:
                    files = await self.container_manager.list_workspace_changes(
                        project_id, start["git_commit"], git_commit
                    )
                    if len(files) <= MAX_SAVED_TASK_CHANGES:
                        meta["workspace_changes"] = {
                            "from_commit": start["git_commit"],
                            "to_commit": git_commit,
                            "files": files,
                        }
                    else:
                        logger.warning(
                            "[SNAPSHOT] project_id=%s task_id=%s changed_files=%d "
                            "limit=%d — not saved; the task diff lists them from the "
                            "open sandbox only",
                            project_id,
                            event_id,
                            len(files),
                            MAX_SAVED_TASK_CHANGES,
                        )
            except Exception:
                logger.exception(
                    "[SNAPSHOT] project_id=%s task_id=%s could not save task changes",
                    project_id, event_id,
                )
        # Persist snapshot
        return await self._save(project_id, {
            "type": snap_type,
            "label": label or snap_type,
            "phase": phase,
            "event_id": event_id,
            "git_commit": git_commit,
            "context_state": state,
            "meta": meta,
            "run_id": run_id,
        })

    async def checkpoint_action(
        self,
        project_id: str,
        *,
        run_id: str,
        action: str,
        label: str,
        input_prefill: str,
        shared_context: Optional[SharedContext] = None,
        phase: Optional[str] = None,
        message: Optional[Dict[str, Any]] = None,
        approval_id: Optional[str] = None,
        approval_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """The revert point of one user action, taken before the action changes the run.
        A context of another run is not used: the run's own is loaded instead. Raises
        ValueError without a run_id."""
        if not run_id:
            raise ValueError(f"project {project_id}: a user action point needs its run")
        checkpoint_at = datetime.now(timezone.utc).isoformat()
        # Revert truncates the chat at this message-store sequence: the store's latest,
        # not a count of the deprecated, always-empty in-memory conversation cache. Read
        # before the slow commit: messages written while it runs come after this point.
        latest = self.message_store.get_latest_sequence if self.message_store else None
        sequence = await latest(project_id) if latest else 0
        waiting, waiting_card = approval_id, approval_data
        if action == "message":
            waiting, waiting_card = await self._pending_card(project_id)
        if getattr(shared_context, "run_id", None) != run_id:
            shared_context = SharedContext(
                project_id, self.storage, run_id=run_id, message_store=self.message_store
            )
            await shared_context.load_from_db()
        state = shared_context.export_state()
        run = await self.storage.get_run(run_id) or {}
        branch = run_branch(run_id)
        try:
            commit, source = await self.container_manager.checkpoint_action(
                project_id, label, branch=branch, last_commit=run.get("last_commit")
            )
        except Exception:
            _log_lost_commit(project_id, "user_message", label, raised=True)
            commit, source = None, "failed"
        else:
            if commit is None:
                _log_lost_commit(project_id, "user_message", label, raised=False)
        tags = ["user_action", "user_message"] + (["approval"] if action in CARD_DECISIONS else [])
        card = approval_data or {}
        return await self._save(project_id, {
            "type": "user_message",
            "label": label,
            "phase": phase,
            "event_id": None,
            "git_commit": commit,
            "context_state": state,
            "meta": {
                "tags": tags,
                "conversation_index": sequence,
                "input_prefill": input_prefill,
                "checkpoint_at": checkpoint_at,
            },
            "run_id": run_id,
            "action": action,
            "message_id": (message or {}).get("id"),
            "message_sequence": (message or {}).get("sequence"),
            "approval_id": waiting,
            "approval_version": version_number(waiting_card) if waiting else None,
            "step": _action_step(action, run, approval_id, card.get("gate_node_id")),
            "branch": branch,
            "commit_source": source,
            "queued_message_ids": [],
        })

    async def _pending_card(
        self, project_id: str
    ) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
        # Not the run's step: it never names a card made after the run finished, and Stop
        # leaves it naming the card Stop cancelled. The chat routes a message to this card.
        if not self.message_store:
            return None, None
        try:
            rows = await self.message_store.get_pending_approvals_for_project(project_id, limit=1)
        except Exception:
            logger.exception(
                "[SNAPSHOT] project_id=%s — pending cards not read; the point names no card",
                project_id,
            )
            return None, None
        card = (rows[0].get("data") or {}) if rows else {}
        return card.get("approval_id"), card

    async def _save(self, project_id: str, snapshot: Dict[str, Any]) -> str:
        snapshot_id = await self.storage.save_snapshot(project_id, snapshot)
        # Emit lifecycle event (fire-and-forget; UI updates list).
        # run_id from shared_context — snapshots are run-scoped (a snapshot
        # belongs to the run that created it).
        try:
            await self.event_emitter.emit(EventSchema.SNAPSHOT_CREATED, snapshot["run_id"], {
                "project_id": project_id,
                "snapshot_id": snapshot_id,
                "type": snapshot["type"],
                "label": snapshot["label"],
                "phase": snapshot["phase"],
            })
        except Exception:
            pass
        return snapshot_id

    async def list_snapshots(self, project_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        return await self.storage.list_snapshots(project_id, limit=limit)

    async def resolve_latest_auction(self, project_id: str) -> Optional[Dict[str, Any]]:
        return await self.storage.get_latest_snapshot_by_types(project_id, [
            "auction_started", "auction_completed"
        ])

    async def restore_snapshot(self, project_id: str, snapshot_id: str) -> Dict[str, Any]:
        snap = await self.storage.get_snapshot(snapshot_id)
        if not snap:
            raise RuntimeError("Snapshot not found")
        # Run-less deliberately: this context only loads, imports and syncs
        # state, then is discarded — it never reaches a runner. The live
        # context is rebuilt by the caller (revert_manager).
        sc = SharedContext.runless(project_id, self.storage, message_store=self.message_store)
        await sc.load_from_db()
        state = snap.get("context_state") or {}
        if isinstance(state, dict):
            state = dict(state)
            state.setdefault("_review_context", {})
        await sc.import_state(state)
        # Reset environment
        try:
            await self.container_manager.reset_environment(project_id)
        except Exception:
            pass
        # Snapshot restore is a new attempt: drop the lockout so get_or_create below
        # does not refuse.
        try:
            self.container_manager.clear_session_unavailable(project_id)
        except Exception:
            pass
        # Checkout repo commit if provided
        commit = snap.get("git_commit")
        workspace = {"workspace_restored": False, "workspace_reason": "no_checkpoint"}
        error = None
        if commit:
            try:
                await self.container_manager.restore_workspace_checkpoint(project_id, commit)
                workspace = {"workspace_restored": True, "workspace_reason": None}
            except CheckpointNotInSandbox:
                workspace["workspace_reason"] = "checkpoint_not_in_sandbox"
            except Exception as exc:
                # If checkout fails, continue with context-only rollback
                workspace["workspace_reason"] = "restore_failed"
                error = exc
        if not workspace["workspace_restored"]:
            logger.warning(
                "[SNAPSHOT] project_id=%s snapshot_id=%s commit=%s reason=%s error=%s — "
                "workspace files not restored",
                project_id,
                snapshot_id,
                commit,
                workspace["workspace_reason"],
                error,
            )
        env_info = await self.container_manager.get_or_create_container(project_id)
        return {"snapshot": snap, "environment": env_info, "workspace": workspace}
