from __future__ import annotations

from typing import Any

from .validator_feedback import check_error, describe_groups, diff_holds, item_id_diff
from .validator_operators import non_empty_string, unique_fields
from .validator_relations import InvalidCheckConfig

ID_SET_PATHS = ("key", "other_key", "id_field", "other_id_field")


def id_set_config_errors(check: dict[str, Any]) -> list[str]:
    errors = [
        f"missing '{path}'"
        for path in ID_SET_PATHS
        if not non_empty_string(check.get(path))
    ]
    if not unique_fields(check.get("fields", [])):
        errors.append("fields must be unique non-empty strings")
    return errors


def check_id_set_config(check: dict[str, Any]) -> None:
    errors = id_set_config_errors(check)
    if errors:
        raise InvalidCheckConfig(f"id_set_equals {'; '.join(errors)}")


def check_id_set_equals(
    check: dict[str, Any],
    value: Any,
    other_value: Any,
) -> dict[str, Any] | None:
    check_id_set_config(check)
    key = check["key"]
    other_key = check["other_key"]
    diff = item_id_diff(
        value,
        other_value,
        id_field=check["id_field"],
        other_id_field=check["other_id_field"],
        fields=check.get("fields", []),
    )
    if diff_holds(diff):
        return None
    shown = describe_groups(**(diff or {}))
    message = f"Key '{key}' must contain each unique ID from '{other_key}'"
    return check_error(
        key,
        f"{message}: {shown}" if shown else message,
        expected=f"same IDs as {other_key}",
        got="missing, extra, duplicate, or invalid ID",
    )
