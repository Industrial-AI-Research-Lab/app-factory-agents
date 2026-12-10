"""Typed reads of saved context and approvals; every miss is a
``ValueReferenceError`` naming the JSON path, so a phase fails on the
field that is wrong rather than on a KeyError three calls later."""

from copy import deepcopy
from typing import Any

from storage.tool_value_store import ValueReferenceError


def as_object(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        raise ValueReferenceError("invalid_research_context", path)
    return value


def required(value: dict, key: str, path: str) -> Any:
    if key not in value:
        raise ValueReferenceError("missing_research_context", f"{path}.{key}")
    return deepcopy(value[key])


def text(value: dict, key: str, path: str) -> str:
    result = required(value, key, path)
    if not isinstance(result, str) or not result.strip():
        raise ValueReferenceError("invalid_research_context", f"{path}.{key}")
    return result


def approved_output(approval: Any, gate: str) -> dict:
    approval = as_object(approval, "$.workflow_approval")
    if approval.get("status") != "approved" or approval.get("gate_node_id") != gate:
        raise ValueReferenceError("research_approval_required", "$.workflow_approval")
    data = as_object(approval.get("data"), "$.workflow_approval.data")
    result = as_object(data.get("agent_result"), "$.workflow_approval.data.agent_result")
    return as_object(result.get("output"), "$.workflow_approval.data.agent_result.output")


async def read_context(agent: Any, key: str) -> Any:
    context = getattr(agent, "shared_context", None)
    if context is None:
        return None
    return await context.read_context_key_async(key)
