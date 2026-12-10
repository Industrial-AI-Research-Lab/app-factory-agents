def writes_one_key(node: dict) -> bool:
    writes = node.get("writes")
    return (
        isinstance(writes, list)
        and len(writes) == 1
        and isinstance(writes[0], str)
        and bool(writes[0].strip())
    )


def tool_node_errors(node: dict) -> list[str]:
    node_id = node.get("id", "<unknown>")
    errors = [
        f"Tool node '{node_id}' must define '{field}'"
        for field in ("operation", "server", "binding")
        if not isinstance(node.get(field), str) or not node[field].strip()
    ]
    if not writes_one_key(node):
        errors.append(f"Tool node '{node_id}' must write exactly one context key")
    return errors


BOUND_NODE_TYPES = ("tool", "map")


def binding_errors(node: dict) -> list[str]:
    if node.get("binding") is None or node.get("type") in BOUND_NODE_TYPES:
        return []
    return [
        f"Node '{node.get('id', '<unknown>')}' of type '{node.get('type')}' cannot"
        " define 'binding'; only tool and map nodes are bound"
    ]
