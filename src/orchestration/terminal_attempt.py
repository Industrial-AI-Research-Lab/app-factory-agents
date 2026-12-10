from __future__ import annotations

import asyncio
from contextvars import ContextVar, Token
from dataclasses import dataclass


@dataclass(frozen=True)
class TerminalAttemptRef:
    project_id: str
    run_id: str
    attempt_id: str


_current_attempt: ContextVar[TerminalAttemptRef | None] = ContextVar(
    "terminal_attempt", default=None
)


def bind_attempt(ref: TerminalAttemptRef) -> Token:
    task = asyncio.current_task()
    if task is not None:
        task.terminal_attempt_ref = ref
    return _current_attempt.set(ref)


def reset_attempt(token: Token) -> None:
    _current_attempt.reset(token)


def current_attempt() -> TerminalAttemptRef | None:
    return _current_attempt.get()


def task_attempt(task: asyncio.Task) -> TerminalAttemptRef | None:
    return getattr(task, "terminal_attempt_ref", None)
