"""Arguments of the knowledge tools that AppFactory pins from saved context: the
approved ontology and index checksums, and the collection a reader queries."""

from typing import Any

from research import roles
from research.context_access import approved_output, as_object, read_context, text
from storage.tool_value_store import ValueReferenceError

ONTOLOGY_PINNED = frozenset(
    {"read_ontology", "validate_fact_batch", "build_collection"}
)
# This role creates the collection, so a collection_result already in context
# is a previous build, never the one its inspect call must match.
COLLECTION_PRODUCERS = frozenset({roles.COLLECTION_ASSEMBLER})
ANALYST_ROLES = frozenset({roles.COLLECTION_ANALYST})
ENTITY_MERGE_ROLES = frozenset({roles.COLLECTION_ASSEMBLER})


async def bind_ontology_pins(agent: Any, operation: str, arguments: dict) -> None:
    approval = await read_context(agent, "workflow_approval")
    if (
        not isinstance(approval, dict)
        or approval.get("status") != "approved"
        or approval.get("gate_node_id") != "approve_ontology"
    ):
        return
    output = approved_output(approval, "approve_ontology")
    if operation in ONTOLOGY_PINNED:
        ontology = as_object(
            output.get("ontology"),
            "$.workflow_approval.data.agent_result.output.ontology",
        )
        arguments["expected_ontology_sha256"] = text(
            ontology, "sha256", "$.workflow_approval.data.agent_result.output.ontology"
        )
    if operation != "read_ontology":
        result = as_object(
            await read_context(agent, "ontology_result"), "$.ontology_result"
        )
        index = as_object(result.get("index"), "$.ontology_result.index")
        arguments["expected_index_sha256"] = text(
            index, "sha256", "$.ontology_result.index"
        )


def require_entity_merge_role(agent: Any, arguments: dict) -> None:
    if arguments.get("entity_merge") is None:
        return
    if (agent.config or {}).get("name") not in ENTITY_MERGE_ROLES:
        raise ValueReferenceError(
            "INPUT_INVALID",
            "$.entity_merge",
            f"entity_merge is only available to {roles.COLLECTION_ASSEMBLER}.",
        )


async def bind_collection_pin(agent: Any, arguments: dict) -> None:
    role = (agent.config or {}).get("name")
    if role in COLLECTION_PRODUCERS:
        return
    result = await read_context(agent, "collection_result")
    if result is None:
        if (
            role in ANALYST_ROLES
            or await read_context(agent, "analysis_result") is not None
        ):
            raise ValueReferenceError("missing_research_context", "$.collection_result")
        return
    result = as_object(result, "$.collection_result")
    collection = as_object(result.get("collection"), "$.collection_result.collection")
    arguments["expected_collection_sha256"] = text(
        collection, "sha256", "$.collection_result.collection"
    )
