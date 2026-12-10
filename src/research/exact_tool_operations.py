import json

from tools.mcp_llm_function_names import rpc_method_snake

DOMAIN_OPERATIONS = (
    "index_documents",
    "search_documents",
    "read_document_fragments",
    "validate_ontology",
    "read_ontology",
    "validate_fact_batch",
    "build_collection",
    "inspect_collection",
    "query_collection",
    "discover_web_sources",
    "snapshot_web_sources",
    "read_web_snapshot",
    "sign_snapshot_quotes",
    "finalize_news_research",
    "validate_calculator_spec",
)
WIRE_OPERATIONS = {
    **{f"d2_{operation}": operation for operation in DOMAIN_OPERATIONS},
    "r_render_report": "render_report",
}
WRITE_OPERATIONS = frozenset(
    {
        "snapshot_web_sources",
        "finalize_news_research",
        "index_documents",
        "validate_ontology",
        "validate_fact_batch",
        "build_collection",
        "query_collection",
        "render_report",
        "attachment_presign_put",
    }
)


FINALIZE_OPERATIONS = frozenset({"finalize_news_research"})


def operation_name(name, rpc_name):
    # MCP tools discovered through the LiteLLM proxy keep a "<server>-" prefix.
    return rpc_method_snake(rpc_name) or WIRE_OPERATIONS.get(name, name)


UNRECORDABLE_RESULT_CODES = (
    "invalid_artifact_result",
    "invalid_discovery_result",
)
# Raised only after a dispatched call: the tool ran, AppFactory could not
# finish recording what it returned.
UPLOAD_CHECK_FAILED = "upload_check_failed"
CAPTURE_FAILED = "capture_failed"
UNRECORDABLE_RESULT_HINT = (
    "The tool ran, but its result could not be recorded; calling it again "
    "with the same inputs will not help."
)
REJECTION_HINTS = {
    "VALUE_REFERENCE_REQUIRED": (
        'This field needs a {"$value_ref": id} returned by an earlier tool call '
        "or supplied in context; literal values are not accepted."
    ),
    "unknown_reference": "No value with this reference id exists in this run.",
    "discarded_reference": "This reference belongs to reverted history.",
    "VALUE_REFERENCE_METHOD": "Use a GET URL to read and a PUT URL to write.",
    "VALUE_REFERENCE_PURPOSE": "A URL reference can only fill a URL argument.",
    "VALUE_REFERENCE_CALL_DUPLICATE": (
        "This operation already ran in this task; use the saved result instead "
        "of calling it again."
    ),
    "invalid_upload_reference": (
        "Use a PUT URL from attachment_presign_put that no earlier call has "
        "written a result to."
    ),
    **{code: UNRECORDABLE_RESULT_HINT for code in UNRECORDABLE_RESULT_CODES},
    UPLOAD_CHECK_FAILED: (
        "Storage did not answer whether the upload exists; the result was not "
        "recorded."
    ),
    CAPTURE_FAILED: "Recording the result failed inside AppFactory.",
}
# Retrying cannot help here, so the rejection does not tell the model to.
NO_RETRY_CODES = frozenset(
    {"VALUE_REFERENCE_CALL_DUPLICATE", *UNRECORDABLE_RESULT_CODES}
)


def _shape(value):
    if isinstance(value, dict):
        return f"an object with keys {sorted(value)}"
    if isinstance(value, list):
        return f"an array of {len(value)} items"
    return f"a {type(value).__name__}"


def schema_mismatch(error):
    expected = json.dumps(error.validator_value, ensure_ascii=False)[:200]
    message = (
        f"Schema rule '{error.validator}' expects {expected}; "
        f"the resolved value here is {_shape(error.instance)}."
    )
    if error.validator == "type" and "object" in expected:
        message += (
            " Write this value as a JSON object literal and put references"
            " only inside its fields."
        )
    return message


def rejection_message(error, dispatched=False):
    hint = error.detail or REJECTION_HINTS.get(
        error.code, "Select a reference of the kind this argument requires."
    )
    if error.code in UNRECORDABLE_RESULT_CODES:
        return hint
    if dispatched:
        return f"The tool ran, but its result could not be recorded. {hint}"
    if error.code in NO_RETRY_CODES:
        return f"The tool was not called. {hint}"
    return (
        f"The tool was not called. {hint} "
        "Fix the arguments at this path and call the tool again."
    )
