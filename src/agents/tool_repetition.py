from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agents.terminal_contract import tool_result_outcome


@dataclass
class RepeatedCall:
    number: int
    outcomes: list[bool | None]
    recorded: bool = False

    def record(self, result: Any) -> None:
        self.outcomes[self.number - 1] = tool_result_outcome(result) in (
            "failed",
            "error",
        )
        self.recorded = True

    def annotate(self, result: Any) -> Any:
        if self.number < 3:
            return result
        previous = self.outcomes[: self.number - 1]
        if all(outcome is True for outcome in previous):
            history = "All previous identical calls returned errors."
        elif any(outcome is False for outcome in previous):
            history = "An answer to this call is already available."
        else:
            history = "Previous identical calls have not all completed yet."
        note = {
            "consecutive_call": self.number,
            "message": (
                f"This is consecutive identical tool call #{self.number}. {history} "
                "If you are waiting for a change, such as task status, you may repeat "
                "the call; otherwise use the existing answer or change the arguments."
            ),
        }
        if isinstance(result, dict):
            return {**result, "AppFactory_repeat": note}
        return {"result": result, "AppFactory_repeat": note}


class ToolRepetitionTracker:
    def __init__(self) -> None:
        self.signature: tuple[Any, str] | None = None
        self.outcomes: list[bool | None] = []

    def begin(self, name: Any, args: Any) -> RepeatedCall:
        try:
            signature = (
                name,
                json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False),
            )
        except (TypeError, ValueError):
            self.signature = None
            self.outcomes = []
        else:
            if signature != self.signature:
                self.outcomes = []
            self.signature = signature
        self.outcomes.append(None)
        return RepeatedCall(len(self.outcomes), self.outcomes)
