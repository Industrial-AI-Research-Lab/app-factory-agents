from __future__ import annotations

from typing import Any, Dict, Optional

from utils.phase_output_contract import PhaseOutputSchemaError, validate_phase_output
from utils.schema_violation import describe_violation

from .validator_feedback import check_error
from .validator_relations import InvalidCheckConfig

MISSING = object()


def check_json_schema(check: Dict[str, Any], value: Any) -> Optional[Dict[str, Any]]:
    try:
        import jsonschema
    except ImportError:
        # A stripped environment is a broken config, not a value the agent
        # can fix — hard-fail.
        raise InvalidCheckConfig("jsonschema library not installed")
    key = check.get("key", "")
    schema = check.get("json_schema")
    if not schema:
        raise InvalidCheckConfig(f"Check on '{key}' missing 'json_schema'")
    if value is None:
        return check_error(key, f"Key '{key}' is missing", got="missing")
    try:
        jsonschema.validate(value, schema)
        return None
    except jsonschema.ValidationError as e:
        key = ".".join([key, *(str(part) for part in e.absolute_path)])
        expected, got, phrase = describe_violation(e)
        message = f"Key '{key}' schema violation: {phrase}"
        return check_error(key, message, expected=expected, got=got)
    except jsonschema.SchemaError as e:
        raise InvalidCheckConfig(
            f"Check on '{key}' has an invalid json_schema: {e.message}"
        )
    except Exception as e:
        # A dangling $ref raises a referencing error that is neither
        # ValidationError nor SchemaError; CancelledError is a BaseException
        # and still propagates.
        raise InvalidCheckConfig(
            f"Check on '{key}' has an unresolvable json_schema (e.g. broken $ref): {e}"
        )


def check_phase_output_schema(
    check: Dict[str, Any],
    value: Any,
    phase_output_schemas: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """`value` is MISSING when the key is absent; None is a value here."""
    key = check.get("key", "")
    source_phase_id = check.get("source_phase_id")
    schema = phase_output_schemas.get(source_phase_id)
    if not isinstance(schema, dict):
        raise InvalidCheckConfig(
            f"Check on '{key}' references phase '{source_phase_id}' without output_schema"
        )
    if value is MISSING:
        return check_error(key, f"Key '{key}' is missing", got="missing")
    try:
        error = validate_phase_output(schema, value)
    except PhaseOutputSchemaError as exc:
        raise InvalidCheckConfig(
            f"Check on '{key}' references invalid phase output_schema: {exc}"
        ) from exc
    if error is None:
        return None
    path = error["path"]
    field_key = f"{key}{path}" if path else key
    return check_error(
        field_key,
        f"Key '{field_key}' schema violation: expected {error['expected']}, got {error['got']}",
        expected=error["expected"],
        got=error["got"],
    )
