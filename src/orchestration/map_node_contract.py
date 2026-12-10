from orchestration.tool_node_contract import writes_one_key
from schemas.node_bounds import MAP_BOUNDS, REJECT_RETRY_BOUNDS

ITEM_CHECK_KINDS = ("json_schema", "value_relation")


def map_setting(node: dict, field: str) -> int:
    value = node.get(field)
    return MAP_BOUNDS[field][2] if value is None else value


def map_node_errors(node: dict) -> list[str]:
    node_id = node.get("id", "<unknown>")
    subject = f"Map node '{node_id}'"
    errors = []
    if node.get("agent_selection") != "direct":
        errors.append(f"{subject} must use direct agent selection")
    for field in ("agent_type", "items_from"):
        if not isinstance(node.get(field), str) or not node[field].strip():
            errors.append(f"{subject} must define '{field}'")
    for field in ("item_key", "binding"):
        value = node.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            errors.append(f"{subject} {field} must be a non-empty string")
    for field, (low, high, _) in MAP_BOUNDS.items():
        value = node.get(field)
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not low <= value <= high
        ):
            errors.append(
                f"{subject} {field} must be an integer between {low} and {high}"
            )
    cap = node.get("max_reject_retries")
    low, high = REJECT_RETRY_BOUNDS
    if cap is not None and (
        isinstance(cap, bool) or not isinstance(cap, int) or not low <= cap <= high
    ):
        errors.append(
            f"{subject} max_reject_retries must be an integer between {low} and {high}"
        )
    if not writes_one_key(node):
        errors.append(f"{subject} must write exactly one context key")
    errors.extend(_item_check_errors(subject, node.get("item_checks")))
    return errors


def _item_check_errors(subject: str, checks) -> list[str]:
    if checks is None:
        return []
    if not isinstance(checks, list):
        return [f"{subject} item_checks must be a list"]
    errors = []
    for index, check in enumerate(checks):
        where = f"{subject} item_checks[{index}]"
        if not isinstance(check, dict):
            errors.append(f"{where} must be an object")
            continue
        if check.get("kind") not in ITEM_CHECK_KINDS:
            errors.append(f"{where} kind must be one of {', '.join(ITEM_CHECK_KINDS)}")
        if str(check.get("key") or "").split(".", 1)[0] != "item":
            errors.append(f"{where} key must be 'item' or start with 'item.'")
    return errors
