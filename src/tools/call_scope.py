from typing import Any, Dict

from schemas import TaskSchema

# These tools file their record under the call's scope, and a call id alone
# repeats across runs. External MCP tools get nothing injected: their args
# go to remote servers verbatim.
SCOPED_TOOLS = frozenset({"ask_human", "tavily_search"})


def call_scope_args(agent: Any, tool_call_id: Any) -> Dict[str, Any]:
    context = getattr(agent, "shared_context", None)
    return {
        "_tool_call_id": tool_call_id,
        "_run_id": getattr(context, "run_id", None),
        "_task_id": TaskSchema.scope(getattr(agent, "current_task", None))["task_id"],
    }
