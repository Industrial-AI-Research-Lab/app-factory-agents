from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional

from .validator_feedback import (
    check_error,
    diff_holds,
    feedback_for_relation,
    relation_diff,
)
from .validator_operators import (
    FIELD_OPERATORS,
    VALUE_RELATION_OPERATORS,
    is_unary,
    missing_path_error,
    needs_other_key,
    non_empty_string,
    other_key_label,
    relation_param_errors,
    unique_fields,
)
from .validator_plan_relations import PLAN_RELATIONS, plan_relation_holds

# Operators whose verdict is "the diff is empty", so the feedback the agent
# reads can never disagree with the reason it was rejected.
DIFF_OPERATORS = frozenset(
    {
        "same_item_ids",
        "field_casefold_subset",
        "field_set_equals",
        "field_unique_disjoint",
    }
)

_SEMANTIC_VERSION = re.compile(
    r"^(0|[1-9][0-9]{0,17})\.(0|[1-9][0-9]{0,17})\.(0|[1-9][0-9]{0,17})$"
)


class InvalidCheckConfig(Exception):
    """Retrying agent output cannot repair a malformed check."""


def relation_config_errors(check: Dict[str, Any]) -> List[str]:
    operator = check.get("operator")
    path_names = ("key", "other_key") if needs_other_key(check) else ("key",)
    errors = [
        missing_path_error(path_name, operator)
        for path_name in path_names
        if not non_empty_string(check.get(path_name))
    ]
    if not isinstance(operator, str) or operator not in VALUE_RELATION_OPERATORS:
        errors.append(f"has unknown value_relation operator '{operator}'")
        return errors
    if operator in FIELD_OPERATORS and not non_empty_string(check.get("field")):
        errors.append(f"{operator} requires a non-empty field")
    errors.extend(relation_param_errors(operator, check))
    fields = check.get("fields")
    if (
        operator == "same_item_ids"
        and fields is not None
        and (not fields or not unique_fields(fields))
    ):
        errors.append("same_item_ids fields must be non-empty unique strings")
    return errors


def check_relation_config(check: Dict[str, Any]) -> None:
    errors = relation_config_errors(check)
    if errors:
        key = check.get("key", "")
        raise InvalidCheckConfig(f"Check on '{key}' {'; '.join(errors)}")


def relation_check_error(
    check: Dict[str, Any], value: Any, other_value: Any
) -> Optional[Dict[str, Any]]:
    """None when the relation holds; the caller has checked the config and
    resolved both sides."""
    key = check.get("key", "")
    other_key = check.get("other_key", "")
    operator = check.get("operator")
    unary = is_unary(operator)
    if operator != "date_not_after":
        if value is None:
            return check_error(key, f"Key '{key}' is missing", got="missing")
        if other_value is None and not unary:
            return check_error(
                key,
                f"Comparison key '{other_key}' is missing",
                expected=f"value from {other_key}",
                got="missing",
            )
    if evaluate_relation(operator, check, value, other_value):
        return None
    diff = relation_diff(check, value, other_value) or {}
    return check_error(
        key,
        feedback_for_relation(check, **diff),
        expected=operator if unary else f"{operator} {other_key_label(check)}",
        got="relation_failed",
    )


def evaluate_relation(
    operator: str, check: Dict[str, Any], value: Any, other_value: Any
) -> bool:
    """Every operator except date_not_after expects the caller to have
    rejected a missing `value`, and a missing `other_value` unless unary."""
    if operator == "date_not_after":
        start = None if value is None else _parse_iso_date(value)
        end = None if other_value is None else _parse_iso_date(other_value)
        return (
            (value is None or start is not None)
            and (other_value is None or end is not None)
            and (start is None or end is None or start <= end)
        )
    if operator == "all_equal":
        return (
            isinstance(value, list)
            and bool(value)
            and all(
                isinstance(item, dict)
                and check["field"] in item
                and item[check["field"]] == other_value
                for item in value
            )
        )
    if operator == "equals":
        return value == other_value
    if operator == "not_equals":
        return value != other_value
    if operator == "semantic_version_greater":
        current_version = _parse_semantic_version(value)
        previous_version = _parse_semantic_version(other_value)
        return (
            current_version is not None
            and previous_version is not None
            and current_version > previous_version
        )
    if operator in DIFF_OPERATORS:
        return diff_holds(relation_diff(check, value, other_value))
    if operator == "contained_in_field":
        return (
            isinstance(value, str)
            and isinstance(other_value, list)
            and any(
                isinstance(item, dict) and item.get(check["field"]) == value
                for item in other_value
            )
        )
    if operator in PLAN_RELATIONS:
        return plan_relation_holds(operator, check, value, other_value)
    return _casefold_values_are_unique(value, other_value)


def _parse_iso_date(value: Any) -> Optional[date]:
    if not isinstance(value, str):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if value == parsed.isoformat() else None


def _casefold_values_are_unique(value: Any, other_value: Any) -> bool:
    if not isinstance(value, list) or not isinstance(other_value, list):
        return False
    combined = [*value, *other_value]
    if any(not isinstance(item, str) or not item.strip() for item in combined):
        return False
    normalized = [item.strip().casefold() for item in combined]
    return len(normalized) == len(set(normalized))


def _parse_semantic_version(value: Any) -> Optional[tuple[int, int, int]]:
    if not isinstance(value, str):
        return None
    match = _SEMANTIC_VERSION.fullmatch(value)
    if match is None:
        return None
    return tuple(int(component) for component in match.groups())
