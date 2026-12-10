from __future__ import annotations

from typing import Any, Dict, List

# Keep save-time and runtime operator vocabularies aligned: otherwise a runnable
# check can be rejected on save, or an accepted check can fail at runtime.
FIELD_OPERATORS = frozenset(
    {
        "all_equal",
        "field_casefold_subset",
        "contained_in_field",
        "field_set_equals",
        "field_unique_disjoint",
        "disjoint_from_field",
        "min_count_by_field",
        "first_item_equals",
        "field_covered_by",
        "field_in_set",
    }
)
UNARY_OPERATORS = frozenset({"unique_pairs_casefold"})
INLINE_VALUE_OPERATORS = frozenset({"field_in_set", "min_count_by_field"})
VALUE_RELATION_OPERATORS = (
    frozenset(
        {
            "equals",
            "not_equals",
            "semantic_version_greater",
            "same_item_ids",
            "date_not_after",
            "casefold_disjoint",
        }
    )
    | FIELD_OPERATORS
    | UNARY_OPERATORS
)
_SCALARS = (str, int, float, bool, type(None))


def is_unary(operator: Any) -> bool:
    return isinstance(operator, str) and operator in UNARY_OPERATORS


def has_inline_values(check: Dict[str, Any]) -> bool:
    operator = check.get("operator")
    return (
        isinstance(operator, str)
        and operator in INLINE_VALUE_OPERATORS
        and check.get("values") is not None
    )


def needs_other_key(check: Dict[str, Any]) -> bool:
    return not is_unary(check.get("operator")) and not has_inline_values(check)


def other_key_label(check: Dict[str, Any]) -> str:
    return "values" if has_inline_values(check) else check.get("other_key", "")


def missing_path_error(path_name: str, operator: Any) -> str:
    if (
        path_name == "other_key"
        and isinstance(operator, str)
        and operator in INLINE_VALUE_OPERATORS
    ):
        return "missing 'other_key' or 'values'"
    return f"missing '{path_name}' or invalid type"


def relation_param_errors(operator: str, check: Dict[str, Any]) -> List[str]:
    errors = _inline_value_errors(operator, check) if has_inline_values(check) else []
    if operator == "unique_pairs_casefold":
        fields = check.get("fields")
        if (
            not isinstance(fields, list)
            or len(fields) != 2
            or any(not isinstance(name, str) or not name.strip() for name in fields)
            or fields[0] == fields[1]
        ):
            errors.append(f"{operator} fields must be two distinct non-empty strings")
    if operator == "min_count_by_field":
        minimum = check.get("min")
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
            errors.append(f"{operator} min must be an integer of at least 1")
    if operator == "field_covered_by":
        if not non_empty_string(check.get("item_field")):
            errors.append(f"{operator} requires a non-empty item_field")
        where = check.get("where")
        if where is not None and (
            not isinstance(where, dict)
            or any(not non_empty_string(name) for name in where)
            or any(not isinstance(value, _SCALARS) for value in where.values())
        ):
            errors.append(f"{operator} where must map field names to scalar values")
    if operator == "field_in_set":
        other_field = check.get("other_field")
        if other_field is not None and not non_empty_string(other_field):
            errors.append(f"{operator} other_field must be a non-empty string")
        if check.get("allow_null") is not None and not isinstance(
            check["allow_null"], bool
        ):
            errors.append(f"{operator} allow_null must be a boolean")
    return errors


def _inline_value_errors(operator: str, check: Dict[str, Any]) -> List[str]:
    values = check["values"]
    errors = []
    other_key = check.get("other_key")
    if other_key is not None and not (
        isinstance(other_key, str) and not other_key.strip()
    ):
        errors.append(f"{operator} takes either other_key or values, not both")
    if (
        not isinstance(values, list)
        or not values
        or any(not non_empty_string(value) for value in values)
        or len(set(values)) != len(values)
    ):
        errors.append(
            f"{operator} values must be a non-empty list of unique non-empty strings"
        )
    if check.get("other_field") is not None:
        errors.append(f"{operator} other_field cannot be used with values")
    return errors


def unique_fields(fields: Any) -> bool:
    return (
        isinstance(fields, list)
        and all(non_empty_string(name) for name in fields)
        and len(fields) == len(set(fields))
    )


def non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())
