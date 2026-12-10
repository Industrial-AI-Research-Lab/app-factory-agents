from copy import deepcopy
from typing import Any

from research.context_access import approved_output, as_object, read_context, text
from storage.tool_value_store import ValueReferenceError


async def collection_pins(agent: Any) -> tuple[str, str]:
    saved = as_object(await read_context(agent, "collection_result"), "$.collection_result")
    collection = as_object(saved.get("collection"), "$.collection_result.collection")
    inspection = as_object(saved.get("inspection"), "$.collection_result.inspection")
    checksums = as_object(inspection.get("input_checksums"), "$.collection_result.inspection.input_checksums")
    return (
        text(collection, "sha256", "$.collection_result.collection"),
        text(checksums, "ontology_sha256", "$.collection_result.inspection.input_checksums"),
    )


def approved_calculator_spec(approved: dict, calculator_id: Any) -> dict:
    proposals = approved.get("proposals")
    if isinstance(calculator_id, str) and isinstance(proposals, list):
        for item in proposals:
            spec = item.get("spec") if isinstance(item, dict) else None
            if isinstance(spec, dict) and spec.get("calculator_id") == calculator_id:
                return deepcopy(spec)
    raise ValueReferenceError("research_approval_required", "$.spec.calculator_id")


async def bind_calculator_arguments(agent: Any, arguments: dict) -> None:
    approved = approved_output(await read_context(agent, "workflow_approval"), "approve_calculators")
    requested = arguments.get("spec")
    spec = approved_calculator_spec(
        approved, requested.get("calculator_id") if isinstance(requested, dict) else None
    )
    collection_sha256, ontology_sha256 = await collection_pins(agent)
    arguments["expected_collection_sha256"] = collection_sha256
    arguments["expected_ontology_sha256"] = ontology_sha256
    spec["collection_sha256"] = collection_sha256
    spec["ontology_sha256"] = ontology_sha256
    arguments["spec"] = spec
