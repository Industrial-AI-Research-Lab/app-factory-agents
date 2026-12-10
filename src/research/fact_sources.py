import logging

from research.output_records import live_records
from research.tool_envelope import result_body

logger = logging.getLogger(__name__)

# Domain result containers whose rows pair a fragment with the document it belongs to.
FRAGMENT_ROWS = {"search_documents": "results", "read_document_fragments": "fragments"}


async def fragment_sources(runtime) -> dict:
    mapping = {}
    for operation, rows_key in FRAGMENT_ROWS.items():
        for record in await live_records(runtime, operation):
            body = result_body(record.get("value"))
            rows = body.get(rows_key) if body is not None else None
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict):
                    continue
                fragment, source = row.get("fragment_id"), row.get("source_id")
                if isinstance(fragment, str) and isinstance(source, str):
                    mapping[fragment] = source
    return mapping


async def bind_fact_sources(runtime, arguments) -> None:
    # The Domain accepts a fact only when evidence.source_id owns evidence.fragment_id.
    # The agent sees both as opaque references and mixes them up across dozens of
    # documents, so the source follows the fragment that was actually read.
    facts = arguments.get("facts")
    if runtime is None or not isinstance(facts, list):
        return
    mapping = None
    bound = unknown = 0
    for fact in facts:
        evidence = fact.get("evidence") if isinstance(fact, dict) else None
        fragment = evidence.get("fragment_id") if isinstance(evidence, dict) else None
        if not isinstance(fragment, str):
            continue
        if mapping is None:
            mapping = await fragment_sources(runtime)
        source = mapping.get(fragment)
        if source is None:
            unknown += 1
            logger.warning(
                "[FACT_SOURCES] project=%s fact=%s — fragment not among captured search/read rows; "
                "evidence.source_id left as given",
                runtime.store.scope.get("project_id"),
                fact.get("id"),
            )
            continue
        if evidence.get("source_id") != source:
            bound += 1
        evidence["source_id"] = source
    if mapping is not None:
        logger.info(
            "[FACT_SOURCES] project=%s facts=%d rebound=%d unknown=%d known_fragments=%d",
            runtime.store.scope.get("project_id"),
            len(facts),
            bound,
            unknown,
            len(mapping),
        )
