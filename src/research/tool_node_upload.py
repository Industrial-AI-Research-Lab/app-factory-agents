import json
import logging
import uuid

from research.value_capture import ARTIFACT_OUTPUTS
from orchestration.tool_node_agent import ToolNodeFailure
from schemas import TaskSchema
from tools import attachment_tools

logger = logging.getLogger(__name__)

PRESIGN_TOOL = "attachment_presign_put"


def presign_schema():
    return next(
        item
        for item in attachment_tools.attachment_tool_schemas()
        if item["function"]["name"] == PRESIGN_TOOL
    )


def deferred_upload(node, agent, runtime, executor):
    """Runtime `deferred` pair for an upload operation: signing a PUT URL
    creates an attachment row, so it waits until the call will be paid."""
    field = ARTIFACT_OUTPUTS[node["operation"]][0]

    async def obtain():
        return {field: await _upload_reference(node, agent, runtime, executor)}

    return frozenset({field}), obtain


async def _upload_reference(node, agent, runtime, executor):
    context = agent.shared_context
    params = {
        "directory": node["server"],
        "filename": f"{node['operation'].replace('_', '-')}.json",
        "content_type": "application/json",
    }
    signed = await attachment_tools.attachment_presign_put(
        executor.storage,
        executor.file_blob_store,
        context.project_id,
        context.tenant_id,
        params,
    )
    if signed.get("status") != "success":
        logger.warning(
            "[TOOL_NODE] node_id=%s operation=%s — presigned PUT refused: %s",
            node["id"],
            node["operation"],
            signed.get("error"),
        )
        raise ToolNodeFailure("attachment_presign_failed", signed.get("error"))
    call_id = f"call_{uuid.uuid4().hex}"
    journal = {
        "run_id": context.run_id,
        "agent_id": agent.agent_id,
        "task_id": TaskSchema.get_id(agent.current_task),
    }
    await context.message_store.append_tool_call(
        context.project_id,
        call_id,
        PRESIGN_TOOL,
        json.dumps(params),
        workflow_node_id=node["id"],
        **journal,
    )
    projected = await runtime.capture(PRESIGN_TOOL, params, signed, call_id)
    await context.message_store.append_tool_result(
        context.project_id, call_id, PRESIGN_TOOL, projected, "ok", **journal
    )
    return projected["url"]
