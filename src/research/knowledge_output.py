from research.context_access import as_object, read_context, required
from research.output_records import (
    ARTIFACT_FIELDS,
    artifact_fields,
    captured_body,
    live_records,
    producer_arguments,
    required_live_record,
)
from storage.tool_value_store import ValueReferenceError

REPORT_VIEW_KEYS = frozenset({"observations", "coverage", "schema_counts"})


async def _fragments_read(runtime):
    reads = await live_records(runtime, "read_document_fragments", "result", "task")
    fragments = {
        fragment["fragment_id"]
        for record in reads
        for fragment in captured_body(record).get("fragments", [])
    }
    if not fragments:
        raise ValueReferenceError(
            "missing_research_artifact", "$.read_document_fragments"
        )
    return reads, fragments


async def _index_identity(runtime, reads):
    """(index artifact, indexed document count): the index this task built, or
    the saved one when the designer only re-read fragments after a rejection."""
    indices = await live_records(runtime, "index_documents", "artifact", "task")
    if indices:
        index = captured_body(indices[-1])
        return index, required(index, "document_count", "$.index")
    prior = as_object(
        await read_context(runtime.agent, "ontology_result"), "$.ontology_result"
    )
    index = as_object(prior.get("index"), "$.ontology_result.index")
    for record in reads:
        await _require_read_of(runtime, record, index)
    coverage = required(prior, "coverage", "$.ontology_result")
    if not isinstance(coverage, list) or not coverage:
        raise ValueReferenceError(
            "invalid_research_context", "$.ontology_result.coverage"
        )
    return index, required(
        coverage[0], "indexed_documents", "$.ontology_result.coverage[0]"
    )


async def _require_read_of(runtime, record, index):
    """A fragment read counts for the saved index only if its GET URL named that attachment."""
    arguments = record["provenance"].get("arguments", {})
    download = as_object(arguments.get("index_url"), "$.index_url")
    if set(download) != {"$value_ref"}:
        raise ValueReferenceError("invalid_reference", "$.index_url")
    origin = (
        await runtime.store.get_record(download["$value_ref"], path="$.index_url")
    )["provenance"]
    if origin.get("method") != "GET" or origin.get("attachment_id") != index.get(
        "attachment_id"
    ):
        raise ValueReferenceError("research_context_mismatch", "$.index_url")


async def _validated_ontology(runtime):
    record = await required_live_record(
        runtime, "validate_ontology", "artifact", "task"
    )
    ontology = artifact_fields(
        captured_body(record),
        ARTIFACT_FIELDS + ("ontology_id", "version"),
        "$.ontology",
    )
    arguments = await producer_arguments(runtime, "validate_ontology", record)
    document = as_object(arguments.get("ontology"), "$.validate_ontology.ontology")
    ontology["base_version"] = required(document, "base_version", "$.ontology")
    return ontology


async def bind_ontology_output(runtime, output):
    reads, fragments = await _fragments_read(runtime)
    index, indexed_documents = await _index_identity(runtime, reads)
    output["index"] = artifact_fields(index, ARTIFACT_FIELDS, "$.index")
    output["ontology"] = await _validated_ontology(runtime)
    manifest = required(output, "manifest", "$.output")
    if not isinstance(manifest, list):
        raise ValueReferenceError("invalid_research_context", "$.manifest")
    output["coverage"] = [
        {
            "approved_documents": len(manifest),
            "indexed_documents": indexed_documents,
            "fragments_read": len(fragments),
            "validated": True,
        }
    ]


def _query_row(artifacts, item, collection_sha256, path):
    item = as_object(item, path)
    attachment_id = item.get("attachment_id")
    if not isinstance(attachment_id, str) or attachment_id not in artifacts:
        raise ValueReferenceError("missing_research_artifact", f"{path}.attachment_id")
    artifact = artifacts[attachment_id]
    if artifact.get("collection_sha256") != collection_sha256:
        raise ValueReferenceError(
            "research_context_mismatch", f"{path}.collection_sha256"
        )
    row = artifact_fields(
        artifact,
        ARTIFACT_FIELDS + ("sql", "collection_sha256", "truncated", "source_refs"),
        path,
    )
    rows = required(artifact, "rows", path)
    if not isinstance(rows, list):
        raise ValueReferenceError("invalid_research_artifact", f"{path}.rows")
    row["row_count"] = len(rows)
    return row


async def bind_analysis_output(runtime, output):
    saved = as_object(
        await read_context(runtime.agent, "collection_result"), "$.collection_result"
    )
    collection = as_object(saved.get("collection"), "$.collection_result.collection")
    output["collection_sha256"] = required(collection, "sha256", "$.collection")
    records = await live_records(runtime, "query_collection", "artifact", "task")
    artifacts = {
        record["value"]["attachment_id"]: captured_body(record) for record in records
    }
    selected = required(output, "query_results", "$.output")
    if not isinstance(selected, list):
        raise ValueReferenceError("invalid_research_context", "$.query_results")
    results = []
    for index, item in enumerate(selected):
        row = _query_row(
            artifacts, item, output["collection_sha256"], "$.query_results"
        )
        if row["attachment_id"] in {result["attachment_id"] for result in results}:
            raise ValueReferenceError(
                "duplicate_research_artifact",
                f"$.query_results[{index}].attachment_id",
            )
        row["question"] = required(item, "question", "$.query_results")
        results.append(row)
    output["query_results"] = results
    if "fact_graph" in output:
        output["fact_graph"] = _query_row(
            artifacts, output["fact_graph"], output["collection_sha256"], "$.fact_graph"
        )
    if "report_views" in output:
        views = as_object(output["report_views"], "$.report_views")
        if set(views) != REPORT_VIEW_KEYS:
            raise ValueReferenceError("invalid_research_context", "$.report_views")
        report_views = {}
        for key in sorted(views):
            row = _query_row(
                artifacts,
                views[key],
                output["collection_sha256"],
                f"$.report_views.{key}",
            )
            row.pop("source_refs", None)
            report_views[key] = row
        output["report_views"] = report_views
