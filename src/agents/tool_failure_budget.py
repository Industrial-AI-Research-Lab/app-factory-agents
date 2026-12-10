from __future__ import annotations

import logging
from typing import Any

from agents.terminal_contract import tool_result_outcome
from schemas.node_bounds import MAX_TOOL_FAILURES_BOUNDS

logger = logging.getLogger(__name__)


def tool_result_failed(result: Any) -> bool:
    if not isinstance(result, dict) or result.get("rejected_before_dispatch") is True:
        return False
    return tool_result_outcome(result) in ("failed", "error")


class ToolFailureLimitExceeded(RuntimeError):
    def __init__(self, tool_name: str, limit: int):
        self.tool_name = tool_name
        self.limit = limit
        super().__init__(
            f"tool_failure_limit_exhausted: {tool_name} failed {limit} times"
        )


class ToolFailureBudget:
    def __init__(self, limit: int | None):
        low, high = MAX_TOOL_FAILURES_BOUNDS
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or not low <= limit <= high
        ):
            raise ValueError(
                f"max_tool_failures must be an integer between {low} and {high}"
            )
        self.limit = limit
        self.failures: dict[str, int] = {}

    def restore(self, pairs: list[dict[str, Any]]) -> None:
        if self.limit is None:
            return
        for pair in pairs:
            call = (pair.get("call") or {}).get("data") or {}
            result = (pair.get("result") or {}).get("data") or {}
            name = call.get("name") or result.get("name")
            payload = result.get("result")
            if isinstance(payload, dict) and payload.get("outcome_unknown") is True:
                recovery = payload.get("recovery")
                if isinstance(recovery, dict) and recovery.get("cause") in (
                    "backend_restart",
                    "runtime_task_lost",
                ):
                    continue
            if name and tool_result_failed(result.get("result")):
                self.failures[name] = self.failures.get(name, 0) + 1

    def check(self) -> None:
        if self.limit is None:
            return
        for name, failures in self.failures.items():
            if failures >= self.limit:
                raise ToolFailureLimitExceeded(name, self.limit)

    def record(self, name: str, result: Any) -> None:
        if self.limit is None or not tool_result_failed(result):
            return
        self.failures[name] = self.failures.get(name, 0) + 1
        logger.warning(
            "[EXECUTE] tool=%s failures=%s limit=%s — tool failure recorded",
            name,
            self.failures[name],
            self.limit,
        )
        self.check()
