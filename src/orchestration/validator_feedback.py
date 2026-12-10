from __future__ import annotations

import json
from collections import Counter
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence

from .validator_operators import has_inline_values, is_unary
from .validator_plan_relations import PLAN_RELATIONS

SHOWN_VALUES = 20
SET_DIFF_GROUPS = ("missing", "extra", "duplicate")
SHOWN_VALUE_CHARS = 120
WHOLE_OUTPUT = "*"

Diff = Dict[str, List[Any]]


def _unique(values: Iterable[Any]) -> List[Any]:
    seen = set()
    result = []
    for value in values:
        marker = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        if marker not in seen:
            seen.add(marker)
            result.append(value)
    return result


def _repeated(values: Sequence[Any]) -> List[Any]:
    counts = Counter(values)
    return _unique(value for value in values if counts[value] > 1)


def _field_strings(items: Any, field: str) -> Optional[List[str]]:
    if not isinstance(items, list):
        return None
    values = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get(field), str):
            return None
        values.append(item[field])
    return values


def _set_diff(actual: List[str], expected: List[str]) -> Diff:
    present, wanted = set(actual), set(expected)
    return {
        "missing": _unique(item for item in expected if item not in present),
        "extra": _unique(item for item in actual if item not in wanted),
        "duplicate": _repeated(actual),
    }


def _set_equals(value, other, field):
    keys = _field_strings(value, field)
    if keys is None or not isinstance(other, list):
        return None
    if any(not isinstance(item, str) for item in other):
        return None
    return _set_diff(keys, other)


def _unique_disjoint(value, other, field):
    own, others = _field_strings(value, field), _field_strings(other, field)
    if own is None or others is None:
        return None
    taken = set(others)
    return {
        "extra": _unique(key for key in own if key in taken),
        "duplicate": _unique(_repeated(own) + _repeated(others)),
    }


def _casefold_subset(value, other, field):
    if not isinstance(value, list) or not isinstance(other, list):
        return None
    if any(not isinstance(item, str) for item in other):
        return None
    allowed = {item.casefold() for item in other}
    outside = {}
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get(field), list):
            return None
        for domain in item[field]:
            if not isinstance(domain, str):
                return None
            if allowed and domain.casefold() not in allowed:
                outside.setdefault(domain.casefold(), domain)
    return {"extra": list(outside.values())}


def _contained(value, other, field):
    if not isinstance(value, str) or not isinstance(other, list):
        return None
    return {"extra": [value]}


def _item_ids(items: Any, field: str) -> Optional[List[str]]:
    if not isinstance(items, list):
        return None
    ids = []
    for item in items:
        if not isinstance(item, dict):
            return None
        identifier = item.get(field)
        if not isinstance(identifier, str) or not identifier.strip():
            return None
        ids.append(identifier)
    return ids


def item_id_diff(
    value: Any,
    other: Any,
    *,
    id_field: str = "id",
    other_id_field: str = "id",
    fields: Optional[Sequence[str]] = None,
) -> Optional[Diff]:
    """The one comparison behind the `same_item_ids` operator and the
    `id_set_equals` check kind: ids are compared verbatim, `fields` must match
    per id, and None means a side is not a list of dicts with string ids."""
    ids, expected = _item_ids(value, id_field), _item_ids(other, other_id_field)
    if ids is None or expected is None:
        return None
    diff = _set_diff(ids, expected)
    diff["duplicate"] = _unique(_repeated(ids) + _repeated(expected))
    if fields:
        current = {item[id_field]: item for item in value}
        wanted = {item[other_id_field]: item for item in other}
        diff["changed"] = [
            identifier
            for identifier in dict.fromkeys(ids)
            if identifier in wanted
            and any(
                name not in current[identifier]
                or name not in wanted[identifier]
                or current[identifier][name] != wanted[identifier][name]
                for name in fields
            )
        ]
    return diff


def diff_holds(diff: Optional[Diff]) -> bool:
    return diff is not None and not any(diff.values())


def _all_equal(value, other, field):
    if not isinstance(value, list):
        return None
    if any(not isinstance(item, dict) for item in value):
        return None
    # Items that lack the field have no value to show, so they are named by
    # their position in the list.
    return {
        "missing": [index for index, item in enumerate(value) if field not in item],
        "extra": _unique(
            item[field] for item in value if field in item and item[field] != other
        ),
    }


_DIFFS = {
    "field_set_equals": _set_equals,
    "field_unique_disjoint": _unique_disjoint,
    "field_casefold_subset": _casefold_subset,
    "contained_in_field": _contained,
    "all_equal": _all_equal,
}


def relation_diff(check: Dict[str, Any], value: Any, other: Any) -> Optional[Diff]:
    """None when the operator has no value diff or the values are not the
    shape the operator compares."""
    operator = check.get("operator")
    if operator in PLAN_RELATIONS:
        return PLAN_RELATIONS[operator](check, value, other)
    if operator == "same_item_ids":
        return item_id_diff(value, other, fields=check.get("fields"))
    diff = _DIFFS.get(operator)
    return diff(value, other, check.get("field")) if diff else None


def feedback_for_relation(check: Dict[str, Any], **groups: Sequence[Any]) -> str:
    operator = check.get("operator")
    message = f"Key '{check.get('key', '')}' failed '{operator}'"
    if is_unary(operator):
        message += " check"
    elif has_inline_values(check):
        message += " comparison with the inline 'values'"
    else:
        message += f" comparison with '{check.get('other_key', '')}'"
    shown = describe_groups(**groups)
    return f"{message}: {shown}" if shown else message


def describe_groups(**groups: Sequence[Any]) -> str:
    names = [name for name in SET_DIFF_GROUPS if name in groups]
    names += [name for name in groups if name not in SET_DIFF_GROUPS]
    return " ".join(
        f"{name}={_listed(values)} ({len(values)} total)"
        for name in names
        if (values := list(groups[name]))
    )


def _listed(values: list) -> str:
    shown = [_shown(value) for value in values[:SHOWN_VALUES]]
    return json.dumps(shown, ensure_ascii=False, default=str)


def _shown(value: Any) -> Any:
    if not isinstance(value, str):
        text = json.dumps(value, ensure_ascii=False, default=str)
        if len(text) <= SHOWN_VALUE_CHARS:
            return value
        value = text
    if len(value) <= SHOWN_VALUE_CHARS:
        return value
    return value[:SHOWN_VALUE_CHARS] + "…"


def check_error(
    key: str,
    message: str,
    expected: Optional[str] = None,
    got: Optional[str] = None,
) -> Dict[str, Any]:
    return {"message": message, "key": key, "expected": expected, "got": got}


def bound_key(key: Any, bound_outputs: Collection[str]) -> bool:
    """`bound_outputs` holds "<context key>.<field>" for each block AppFactory
    fills in the preceding node's own writes, a deeper
    "<context key>.<field>.<subfield>" for the one part of a block that the
    model's tool call otherwise supplies, or "<context key>.*" when AppFactory
    fills all of it."""
    parts = [part for part in str(key or "").split(".") if part]
    if parts and f"{parts[0]}.{WHOLE_OUTPUT}" in bound_outputs:
        return True
    return any(
        ".".join(parts[:depth]) in bound_outputs for depth in range(2, len(parts) + 1)
    )


def build_feedback(
    errors: List[str], details: List[Dict[str, Any]], bound_outputs: Collection[str]
) -> str:
    if not errors:
        return ""
    bound = [
        detail.get("key")
        for detail in details
        if bound_key(detail.get("key"), bound_outputs)
    ]
    fixes = [
        error
        for error, detail in zip(errors, details)
        if not bound_key(detail.get("key"), bound_outputs)
    ]
    lines = []
    if fixes:
        lines = ["Validation failed. Fix the following format issues and retry:"]
        lines += [f"{i}. {e}" for i, e in enumerate(fixes, 1)]
        # Agents read "web_research_result.brief" literally and wrap their
        # answer in that key, which fails the same check again on every retry.
        lines.append(
            "Keys start with the context key your step writes: "
            "'<key>.brief' means the 'brief' field of your own final JSON. "
            "Return the corrected object itself, not wrapped in the context key."
        )
    if bound:
        lines.append(
            "AppFactory fills these fields itself; do not write them, "
            "your answer cannot fix them: " + ", ".join(bound)
        )
    return "\n".join(lines)
