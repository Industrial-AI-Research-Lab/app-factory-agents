import logging
import uuid

from orchestration.tool_node_agent import ToolNodeFailure
from research.exact_tool_operations import operation_name
from research.exact_tool_reuse import SINGLE_UPLOAD_OPERATIONS
from research.exact_tool_runtime import ExactToolRuntime
from research.output_records import latest_live_record
from research.tool_node_upload import deferred_upload, presign_schema

logger = logging.getLogger(__name__)


def tool_operation(tool):
    return operation_name(tool.get("name"), tool.get("rpc_name"))


async def call_tool_node(node, agent, schema, executor):
    runtime = ExactToolRuntime(agent, [schema, presign_schema()])
    await _refuse_after_unpaired(node, runtime)
    deferred = None
    if node["operation"] in SINGLE_UPLOAD_OPERATIONS:
        deferred = deferred_upload(node, agent, runtime, executor)
    result = await runtime.execute(
        {
            "tool": schema["function"]["name"],
            "args": {},
            "tool_call_id": f"call_{uuid.uuid4().hex}",
        },
        deferred,
    )
    if result.get("status") == "error":
        error = result.get("error") if isinstance(result.get("error"), dict) else {}
        raise ToolNodeFailure(
            error.get("code") or "TOOL_RESULT_ERROR",
            error.get("message"),
            result.get("outcome_unknown") is True,
        )
    return await runtime.resolve_output({"status": "ok"})


async def _refuse_after_unpaired(node, runtime):
    # The runtime never reuses an unpaired result and guards repeats only
    # within one task, so a re-entered node would pay for the call again.
    latest = await latest_live_record(
        runtime, node["operation"], scope="run", include_unpaired=True
    )
    if latest is None or latest["provenance"].get("status") != "unpaired":
        return
    call_id = latest["provenance"].get("tool_call_id")
    logger.warning(
        "[TOOL_NODE] node_id=%s operation=%s tool_call_id=%s — latest result"
        " is unpaired; not calling again",
        node["id"],
        node["operation"],
        call_id,
    )
    raise ToolNodeFailure(
        "tool_result_unpaired",
        f"the result of tool_call_id={call_id} could not be recorded",
        tool_call_id=call_id,
    )
