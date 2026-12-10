import copy
from typing import Any


def clone_agent_for_task(prototype: Any) -> Any:
    """A shallow copy that shares context, token, config and runtime deps with
    `prototype` but none of the state one execute_task mutates, so two copies
    can run tasks at the same time."""
    clone = copy.copy(prototype)
    clone.current_task = None
    clone.delegation_reviewers = None
    clone._delegation_trajectory = []
    clone._exact_tool_runtime = None
    return clone
