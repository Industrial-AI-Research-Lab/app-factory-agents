from __future__ import annotations

import logging
from typing import Optional

from orchestration.node_bindings import bound_output_fields
from orchestration.validator_feedback import WHOLE_OUTPUT

logger = logging.getLogger(__name__)

WRITER_TYPES = ("phase", "tool", "map")


def _preceding_writers(validator_id: str, workflow_def: dict) -> list[dict]:
    nodes = {node["id"]: node for node in workflow_def.get("nodes") or []}
    writers: dict[str, dict] = {}
    seen, pending = {validator_id}, [validator_id]
    while pending:
        target = pending.pop()
        for edge in workflow_def.get("edges") or []:
            if edge.get("to") != target or edge.get("condition") == "rejected":
                continue
            source = nodes.get(edge.get("from"))
            if source is None:
                continue
            if source.get("type") in WRITER_TYPES:
                writers[source["id"]] = source
            elif source.get("type") == "validator" and source["id"] not in seen:
                seen.add(source["id"])
                pending.append(source["id"])
    return list(writers.values())


def validator_bound_outputs(validator_id: str, workflow_def: dict) -> set[str]:
    """What AppFactory fills in the writes of the one phase, tool or map node
    this validator checks; empty when no single such node precedes it."""
    writers = _preceding_writers(validator_id, workflow_def)
    return node_bound_outputs(writers[0]) if len(writers) == 1 else set()


def node_bound_outputs(node: dict) -> set[str]:
    writes = [key for key in node.get("writes") or [] if isinstance(key, str)]
    # No model writes a tool node's output, so AppFactory fills all of it.
    if node.get("type") == "tool":
        return {f"{key.strip()}.{WHOLE_OUTPUT}" for key in writes}
    # Without a binding a map node writes the raw list of item answers, so
    # nothing in it is AppFactory's; with one it writes the value the binding
    # builds, whose bound blocks the task type names as for a phase.
    if node.get("type") == "map" and not node.get("binding"):
        return set()
    fields = bound_output_fields(node.get("task_type") or node["id"])
    return {f"{key}.{field}" for key in writes for field in fields}


def bound_field_rejection(node: dict, node_result: dict) -> Optional[dict]:
    details = node_result.get("error_details") or []
    bound_keys = node_result.get("bound_keys") or []
    if not details or len(bound_keys) != len(details):
        return None
    logger.error(
        "[ENGINE] node_id=%s keys=%s — validator rejected only fields AppFactory fills",
        node["id"],
        bound_keys,
    )
    return {
        "status": "failed",
        "reason": "validator_bound_field_rejected",
        "error": node_result.get("feedback")
        or f"Validator '{node['id']}' rejected fields AppFactory fills",
        "node_id": node["id"],
        "failed_keys": bound_keys,
        "validator_errors": details,
    }
