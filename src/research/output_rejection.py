import logging

from storage.tool_value_store import ValueReferenceError

logger = logging.getLogger(__name__)

KNOWN_ID_LIMIT = 20

# The run, not the answer, is missing something here, so another model turn
# would spend tokens on an error the model cannot fix.
SYSTEM_CODES = frozenset(
    {
        "invalid_output_schema",
        "invalid_research_context",
        "invalid_stored_value",
        "missing_research_artifact",
        "missing_research_context",
        "missing_research_task",
        "missing_scope",
        "reference_storage_failed",
        "research_artifact_not_ready",
        "research_context_mismatch",
    }
)
REFERENCE_CODES = frozenset({"unknown_reference", "discarded_reference"})
REFERENCE_REASON = "this value is not a reference this task can use"
VALUE_REASON = "this value is not what the final JSON needs here"


def output_repairable(error: ValueReferenceError) -> bool:
    return error.code not in SYSTEM_CODES


def _reason(error: ValueReferenceError) -> str:
    if error.code in REFERENCE_CODES or error.code.startswith("VALUE_REFERENCE_"):
        return REFERENCE_REASON
    return error.detail or VALUE_REASON


async def output_rejection_message(runtime, error: ValueReferenceError) -> str:
    try:
        ids = await runtime.references.known_ids(
            error.path, task_id=runtime.task_id, limit=KNOWN_ID_LIMIT
        )
    except ValueReferenceError as lookup_error:
        logger.warning(
            "[SAVE_OUTPUT] task_id=%s code=%s — known reference ids unavailable",
            runtime.task_id,
            lookup_error.code,
        )
        ids = []
    return "\n".join(
        [
            f"=== OUTPUT REJECTED === code={error.code} path={error.path}: "
            + _reason(error),
            f"Known reference ids for this path (first {KNOWN_ID_LIMIT}): "
            + (", ".join(ids) or "none"),
            "Send the whole final JSON again with this value corrected.",
        ]
    )
