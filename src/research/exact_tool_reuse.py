import logging

from research.exact_tool_operations import FINALIZE_OPERATIONS
from research.finalization import (
    PAID_OPERATIONS,
    finalization_digest,
    paid_input_digest,
    saved_finalization,
)
from research.output_records import latest_live_record
from tools.value_references import ValueReferenceError

logger = logging.getLogger(__name__)

SINGLE_UPLOAD_OPERATIONS = frozenset({"snapshot_web_sources", "finalize_news_research"})


async def saved_call(runtime, operation, given, prepared):
    """Return (input_digest, live result of an identical earlier call or None).

    Raises before dispatch when a paid operation already ran in this task and
    left nothing to reuse, or when a new call would overwrite a saved artifact."""
    if operation in FINALIZE_OPERATIONS:
        digest = await finalization_digest(runtime, given, prepared, operation)
        previous = await saved_finalization(runtime, digest, operation)
    elif operation in PAID_OPERATIONS:
        digest = paid_input_digest(operation, prepared)
        previous = await latest_live_record(runtime, operation, input_digest=digest)
        if previous is None:
            await _refuse_second_paid_call(runtime, operation)
    else:
        return None, None
    if previous is None and operation in SINGLE_UPLOAD_OPERATIONS:
        await _refuse_used_upload(runtime, given)
    return digest, previous


async def _refuse_second_paid_call(runtime, operation):
    if not isinstance(runtime.task_id, str) or not runtime.task_id:
        logger.warning(
            "[VALUE_REF] project_id=%s operation=%s — no current task;"
            " duplicate-call guard skipped",
            runtime.store.scope["project_id"],
            operation,
        )
        return
    if await latest_live_record(
        runtime, operation, scope="task", include_unpaired=True
    ):
        raise ValueReferenceError("VALUE_REFERENCE_CALL_DUPLICATE", "$.tool")


async def _refuse_used_upload(runtime, given):
    token = given.get("upload_url")
    if not isinstance(token, dict) or set(token) != {"$value_ref"}:
        return
    upload = await runtime.store.get_record(token["$value_ref"], path="$.upload_url")
    attachment_id = upload["provenance"].get("attachment_id")
    if attachment_id and await latest_live_record(
        runtime, None, "artifact", attachment_id=attachment_id
    ):
        raise ValueReferenceError("invalid_upload_reference", "$.upload_url")


async def replay_saved_call(
    runtime, name, call_id, previous, input_digest, anchor_message_id=None
):
    origin = previous["provenance"]
    reused_from = origin.get("reused_from") or origin["tool_call_id"]
    event = {
        "tool": name,
        "operation": runtime.operations[name],
        "reused_from": reused_from,
        "input_digest": input_digest,
        "project_id": runtime.store.scope["project_id"],
        "task_id": runtime.task_id,
    }
    logger.info(
        "[VALUE_REF] project_id=%s task_id=%s operation=%s reused_from=%s"
        " input_digest=%s — identical call reused",
        event["project_id"],
        event["task_id"],
        event["operation"],
        reused_from,
        input_digest,
    )
    result = await runtime.capture(
        name,
        origin["arguments"],
        previous["value"],
        call_id,
        input_digest,
        reused_from=reused_from,
        anchor_message_id=anchor_message_id,
    )
    emitter = getattr(runtime.agent, "event_emitter", None)
    if emitter is not None:
        await emitter.emit("tool_reused", runtime.store.scope["run_id"], event)
    return result
