import logging

from research.exact_tool_operations import rejection_message

logger = logging.getLogger(__name__)


def error_envelope(error, dispatched):
    return {
        "status": "error",
        "error": {
            "code": error.code,
            "path": error.path,
            "message": rejection_message(error, dispatched),
        },
    }


def rejected_call(runtime, name, error, dispatched, dispatched_write):
    logger.warning(
        "[VALUE_REF] project_id=%s tool=%s code=%s path=%s — call rejected",
        runtime.store.scope["project_id"],
        name,
        error.code,
        error.path,
    )
    failure = error_envelope(error, dispatched)
    if dispatched_write:
        failure["outcome_unknown"] = True
    elif not dispatched:
        failure["rejected_before_dispatch"] = True
    return failure
