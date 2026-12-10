"""Which saved values AppFactory writes into a call's arguments depends on the
operation and the current task type, never on what the model sent."""

from copy import deepcopy
from typing import Any

from research.broad_bindings import BROAD_OPERATIONS, bind_broad_arguments
from research.calculator_bindings import bind_calculator_arguments
from research.context_access import as_object
from research.fact_sources import bind_fact_sources
from research.knowledge_bindings import (
    bind_collection_pin,
    bind_ontology_pins,
    require_entity_merge_role,
)
from research.report_bindings import bind_report_data

INDEX_READERS = frozenset(
    {
        "read_ontology",
        "validate_fact_batch",
        "build_collection",
        "search_documents",
        "read_document_fragments",
    }
)
COLLECTION_READERS = frozenset(
    {"inspect_collection", "query_collection", "render_report"}
)


async def bind_research_arguments(
    agent: Any, operation: str, args: dict, runtime: Any = None
) -> dict:
    arguments = deepcopy(as_object(args, "$"))
    if operation in BROAD_OPERATIONS:
        await bind_broad_arguments(agent, operation, arguments, runtime)
    elif operation in INDEX_READERS:
        if operation == "build_collection":
            require_entity_merge_role(agent, arguments)
        await bind_ontology_pins(agent, operation, arguments)
        if operation == "validate_fact_batch":
            await bind_fact_sources(runtime, arguments)
    elif operation in COLLECTION_READERS:
        await bind_collection_pin(agent, arguments)
        if operation == "render_report":
            await bind_report_data(agent, arguments)
    elif operation == "validate_calculator_spec":
        await bind_calculator_arguments(agent, arguments)
    return arguments
