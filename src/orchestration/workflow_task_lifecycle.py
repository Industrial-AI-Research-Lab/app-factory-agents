"""Workflow asyncio.Task outcome classification and child-task cancellation."""

from __future__ import annotations

import asyncio
import logging
import weakref
from enum import Enum
from typing import Iterable
from storage.terminal_attempt import TERMINAL_PERSISTENCE_BLOCKER

logger = logging.getLogger(__name__)

# Tasks cancelled via cancel_project / shutdown — not unexpected cancel.
_explicit_cancel_tasks: weakref.WeakSet[asyncio.Task] = weakref.WeakSet()


def mark_workflow_task_explicit_cancel(task: asyncio.Task) -> None:
    """Record intentional cancellation before task.cancel()."""
    _explicit_cancel_tasks.add(task)


def is_workflow_task_explicit_cancel(task: asyncio.Task) -> bool:
    return task in _explicit_cancel_tasks

UNEXPECTED_CANCEL_REASON = "workflow_task_cancelled_unexpectedly"
ABNORMAL_TERMINAL_RESUME_BLOCKED = TERMINAL_PERSISTENCE_BLOCKER
REPEATED_RUNTIME_LOSS = "repeated_runtime_loss"
SESSION_UNAVAILABLE_STOP = "session_unavailable"
TOOL_INTERRUPTED_BEFORE_RESULT = "tool interrupted before result was recorded"


class SessionUnavailableStopError(Exception):
    """Sandbox session locked out; attempt stops and may resume after /recover."""

    def __init__(self, tool_name: str = "", call_id: str = ""):
        self.tool_name = tool_name
        self.call_id = call_id
        super().__init__(SESSION_UNAVAILABLE_STOP)


class ResumeBlockedLookupError(Exception):
    """Active run could not be read to verify resume safety."""


def raise_if_session_unavailable(
    result: dict,
    tool_name: str,
    call_id: str = "",
) -> None:
    """Stop the agent loop when the sandbox session is locked out (resumable)."""
    if not isinstance(result, dict):
        return
    from schemas.infra_error import InfraErrorType

    code = result.get("code") or result.get("error_type")
    if code == InfraErrorType.SESSION_UNAVAILABLE.value:
        raise SessionUnavailableStopError(tool_name, call_id)
    if result.get("session_state") == "unavailable":
        raise SessionUnavailableStopError(tool_name, call_id)


class WorkflowTaskOutcome(str, Enum):
    SUCCESS = "success"
    EXPLICIT_CANCEL = "explicit_cancel"
    UNEXPECTED_CANCEL = "unexpected_cancel"
    EXCEPTION = "exception"


def classify_workflow_task_outcome(
    task: asyncio.Task,
    *,
    project_cancelled: bool,
) -> WorkflowTaskOutcome:
    """Classify a finished workflow runtime task for terminal persistence."""
    if task.cancelled():
        if project_cancelled or is_workflow_task_explicit_cancel(task):
            return WorkflowTaskOutcome.EXPLICIT_CANCEL
        return WorkflowTaskOutcome.UNEXPECTED_CANCEL
    exc = task.exception()
    if exc is not None:
        return WorkflowTaskOutcome.EXCEPTION
    return WorkflowTaskOutcome.SUCCESS


async def cancel_and_await(
    tasks: Iterable[asyncio.Task],
    *,
    label: str = "child",
) -> None:
    """Cancel child tasks and await completion before the parent returns."""
    children = list(dict.fromkeys(t for t in tasks if t is not None))
    pending = [t for t in children if not t.done()]
    for task in pending:
        task.cancel()

    if not children:
        return

    drain = asyncio.gather(*children, return_exceptions=True)
    interrupted = None
    while True:
        try:
            outcomes = await asyncio.shield(drain)
            break
        except asyncio.CancelledError as exc:
            interrupted = exc

    for task, outcome in zip(children, outcomes):
        if task in pending and isinstance(outcome, Exception):
            logger.warning(
                "[WORKFLOW_TASK] %s task=%s raised during cancel-and-await: %s",
                label,
                getattr(task, "get_name", lambda: "child")(),
                outcome,
            )
    if interrupted is not None:
        raise interrupted
