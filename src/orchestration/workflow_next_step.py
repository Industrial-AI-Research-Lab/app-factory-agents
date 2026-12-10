from typing import Any, Dict, List, Optional

APPROVED = "approved"
REJECTED = "rejected"


def find_conditioned_edge(
    current_id: str, condition: str, edges: List[dict]
) -> Optional[str]:
    for edge in edges:
        if edge["from"] == current_id and edge.get("condition") == condition:
            return edge["to"]
    return None


def find_default_edge(current_id: str, edges: List[dict]) -> Optional[str]:
    for edge in edges:
        if edge["from"] == current_id and not edge.get("condition"):
            return edge["to"]
    return None


def nodes_downstream(workflow_def: dict, node_id: str) -> set:
    """Ids reachable from ``node_id`` along forward edges; a ``rejected`` edge
    leads back to earlier work, so it does not count."""
    forward: Dict[Any, List[Any]] = {}
    for edge in workflow_def.get("edges") or []:
        if edge.get("condition") != REJECTED:
            forward.setdefault(edge.get("from"), []).append(edge.get("to"))
    seen: set = set()
    pending = [node_id]
    while pending:
        for target in forward.get(pending.pop(), []):
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return seen


def node_label(node: dict) -> Optional[str]:
    label = node.get("label")
    if isinstance(label, str) and label.strip():
        return label.strip()
    return None


def describe_node(node: dict) -> Dict[str, Any]:
    return {"node_id": node["id"], "type": node.get("type"), "label": node_label(node)}


def next_workflow_step(
    workflow_def: dict,
    from_node_id: str,
    condition: Optional[str] = None,
    *,
    fall_back_to_default: bool = False,
) -> Optional[Dict[str, Any]]:
    """First non-validator node reached from ``from_node_id``, routed like the engine:
    validators pass through their approved edge, then the unconditioned one.
    ``None`` means no route (missing edge, unknown node or validator loop)."""
    edges = workflow_def.get("edges") or []
    nodes = {node.get("id"): node for node in workflow_def.get("nodes") or []}

    if from_node_id not in nodes:
        return None

    if condition is None:
        next_id = find_default_edge(from_node_id, edges)
    else:
        next_id = find_conditioned_edge(from_node_id, condition, edges)
        if next_id is None and fall_back_to_default:
            next_id = find_default_edge(from_node_id, edges)

    seen = set()
    while next_id is not None and next_id not in seen:
        seen.add(next_id)
        node = nodes.get(next_id)
        if node is None:
            return None
        if node.get("type") != "validator":
            return describe_node(node)
        validator_id = next_id
        next_id = find_conditioned_edge(validator_id, APPROVED, edges)
        if next_id is None:
            next_id = find_default_edge(validator_id, edges)
    return None


def approval_next_steps(
    workflow_def: dict,
    gate_id: str,
    refine_id: Optional[str],
) -> Dict[str, Optional[Dict[str, Any]]]:
    nodes = {node.get("id"): node for node in workflow_def.get("nodes") or []}
    revise_node = nodes.get(refine_id) if refine_id else None
    return {
        "approve": next_workflow_step(
            workflow_def, gate_id, APPROVED, fall_back_to_default=True
        ),
        "reject": next_workflow_step(
            workflow_def, gate_id, REJECTED, fall_back_to_default=True
        ),
        "revise": describe_node(revise_node) if revise_node else None,
    }
