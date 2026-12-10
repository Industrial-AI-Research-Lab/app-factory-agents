from storage.tool_value_store import ValueReferenceError
from utils.phase_output_contract import PhaseOutputSchemaError, first_phase_output_error
from utils.schema_violation import describe_violation, json_path

OUTPUT_SCHEMA_VIOLATION = "OUTPUT_SCHEMA_VIOLATION"
INVALID_OUTPUT_SCHEMA = "invalid_output_schema"


def check_output_schema(output, schema: dict) -> None:
    """Raises ValueReferenceError so a violation enters the same repair loop
    as a bad reference, before anything reaches SharedContext."""
    try:
        error = first_phase_output_error(schema, output)
    except PhaseOutputSchemaError:
        raise ValueReferenceError(INVALID_OUTPUT_SCHEMA) from None
    if error is not None:
        raise ValueReferenceError(
            OUTPUT_SCHEMA_VIOLATION,
            json_path(error.absolute_path),
            describe_violation(error)[2],
        )
