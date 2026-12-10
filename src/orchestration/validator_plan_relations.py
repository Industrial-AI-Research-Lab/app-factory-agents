"""Each operator returns its violations grouped by feedback name — every group
empty means the relation holds — or None when the values are not the shape the
operator compares, which fails the check without a diff."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Optional

Violations = Dict[str, List[Any]]
_WRONG_TYPE = object()


def unique_pairs_casefold(check, value, other) -> Optional[Violations]:
    first, second = check["fields"]
    if not isinstance(value, list):
        return None
    pairs = []
    for item in value:
        if not isinstance(item, dict):
            return None
        text, part = item.get(first), _normalised_part(item.get(second))
        if not isinstance(text, (str, type(None))) or part is _WRONG_TYPE:
            return None
        pairs.append((None if text is None else text.strip().casefold(), part))
    counts = Counter(pairs)
    return {
        "duplicate": [
            [text, list(part) if isinstance(part, tuple) else part]
            for (text, part), count in counts.items()
            if count > 1
        ]
    }


def _normalised_part(value: Any) -> Any:
    # An empty list filters nothing, so it pairs like an absent field.
    if value is None or value == []:
        return None
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, list) and all(isinstance(part, str) for part in value):
        return tuple(sorted(part.strip().casefold() for part in value))
    return _WRONG_TYPE


def disjoint_from_field(check, value, other) -> Optional[Violations]:
    field = check["field"]
    if not isinstance(value, list) or not _strings(other):
        return None
    blocked = [(host, host.strip().casefold()) for host in other if host.strip()]
    hits = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            return None
        domains = item.get(field)
        if domains is None:
            continue
        if not _strings(domains):
            return None
        for domain in domains:
            host = domain.strip().casefold()
            hits += [
                {"item": index, "domain": domain, "excluded": excluded}
                for excluded, bare in blocked
                if host == bare or host.endswith("." + bare)
            ]
    return {"excluded": hits}


def min_count_by_field(check, value, other) -> Optional[Violations]:
    field, minimum = check["field"], check["min"]
    if not isinstance(value, list) or not _strings(other):
        return None
    if any(not isinstance(item, dict) for item in value):
        return None
    counts = Counter(item[field] for item in value if isinstance(item.get(field), str))
    return {
        "below_min": [
            {"value": wanted, "count": counts[wanted], "min": minimum}
            for wanted in dict.fromkeys(other)
            if counts[wanted] < minimum
        ]
    }


def first_item_equals(check, value, other) -> Optional[Violations]:
    if not isinstance(value, list):
        return None
    first = (
        value[0].get(check["field"]) if value and isinstance(value[0], dict) else None
    )
    if (
        isinstance(first, str)
        and isinstance(other, str)
        and first.strip().casefold() == other.strip().casefold()
    ):
        return {"mismatch": []}
    return {"mismatch": [{"first": first, "expected": other}]}


def field_covered_by(check, value, other) -> Optional[Violations]:
    field, item_field = check["field"], check["item_field"]
    where = check.get("where") or {}
    if not isinstance(value, list) or not isinstance(other, list):
        return None
    covered = set()
    for item in other:
        if not isinstance(item, dict):
            return None
        ids = item.get(field)
        if ids is None:
            continue
        if not _strings(ids):
            return None
        covered.update(ids)
    uncovered, named = [], set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            return None
        if not all(_same(item.get(name), wanted) for name, wanted in where.items()):
            continue
        identifier = item.get(item_field)
        if not isinstance(identifier, str):
            uncovered.append({"item": index, "id": None})
        elif identifier not in covered and identifier not in named:
            named.add(identifier)
            uncovered.append(identifier)
    return {"uncovered": uncovered}


def _same(value: Any, wanted: Any) -> bool:
    # bool is an int subclass, so equality alone lets `true` match `1`.
    return type(value) is type(wanted) and value == wanted


def field_in_set(check, value, other) -> Optional[Violations]:
    field = check["field"]
    allowed = _allowed_values(other, check.get("other_field"))
    if allowed is None or not isinstance(value, list):
        return None
    unknown = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            return None
        current = item.get(field)
        if current is None:
            if check.get("allow_null") is not True:
                unknown.append({"item": index, "value": None})
            continue
        unknown += [
            {"item": index, "value": element}
            for element in (current if isinstance(current, list) else [current])
            if not isinstance(element, str) or element not in allowed
        ]
    return {"unknown": unknown}


def _allowed_values(other: Any, other_field: Optional[str]) -> Optional[set]:
    if other_field is None:
        return set(other) if _strings(other) else None
    if not isinstance(other, list):
        return None
    allowed = set()
    for item in other:
        if not isinstance(item, dict):
            return None
        value = item.get(other_field)
        if value is None:
            continue
        if not isinstance(value, str):
            return None
        allowed.add(value)
    return allowed


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


PLAN_RELATIONS: Dict[
    str, Callable[[Dict[str, Any], Any, Any], Optional[Violations]]
] = {
    "unique_pairs_casefold": unique_pairs_casefold,
    "disjoint_from_field": disjoint_from_field,
    "min_count_by_field": min_count_by_field,
    "first_item_equals": first_item_equals,
    "field_covered_by": field_covered_by,
    "field_in_set": field_in_set,
}


def plan_relation_holds(operator: str, check, value, other) -> bool:
    violations = PLAN_RELATIONS[operator](check, value, other)
    return violations is not None and not any(violations.values())
