from typing import Any, Dict

from schemas import TaskSchema
from telemetry.run_context import _current_context

# These tools file their record under the call's scope, and a call id alone
# repeats across runs. External MCP tools get nothing injected: their args
# go to remote servers verbatim.
SCOPED_TOOLS = frozenset({"ask_human", "generate_image", "tavily_search"})


def scoped_run_id(shared_context: Any = None) -> str | None:
    """A chat in an older Run runs under its own trace scope while shared_context.run_id points at the active Run; charge the former."""
    trace = _current_context()
    if trace is not None and trace.run_id:
        return trace.run_id
    if shared_context is not None:
        return getattr(shared_context, "run_id", None)
    return None


def call_scope_args(agent: Any, tool_call_id: Any) -> Dict[str, Any]:
    context = getattr(agent, "shared_context", None)
    return {
        "_tool_call_id": tool_call_id,
        "_run_id": scoped_run_id(context),
        "_task_id": TaskSchema.scope(getattr(agent, "current_task", None))["task_id"],
    }
