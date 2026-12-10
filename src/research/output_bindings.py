from copy import deepcopy

from research.broad_output import BROAD_TASK_TYPES, bind_broad_output
from research.calculator_output import (
    bind_calculator_output,
    bind_calculator_proposals,
)
from research.output_records import ARTIFACT_FIELDS
from research.knowledge_output import bind_analysis_output, bind_ontology_output
from research.output_records import (
    artifact_fields,
    captured_body,
    live_records,
    required_live_record,
)
from research.context_access import as_object, read_context, required
from research.task_types import current_task_type
from storage.tool_value_store import ValueReferenceError
from research.bound_fields import BOUND_OUTPUT_FIELDS

# Agents sometimes answer {"web_research_result": {...}} after a validator names
# that context key; the phase output is the inner object.
RESEARCH_CONTEXT_KEYS = frozenset(
    {
        "web_research_result",
        "web_review",
        "ontology_result",
        "collection_result",
        "analysis_result",
        "calculator_proposals",
        "calculator_result",
        "report_result",
    }
)


async def _source_artifacts(runtime, record, returned):
    requested = (record["provenance"].get("arguments") or {}).get("source_artifacts")
    requested = requested if isinstance(requested, list) else []
    if not isinstance(returned, list):
        raise ValueReferenceError(
            "invalid_research_artifact", "$.render_report.source_artifacts"
        )
    artifacts = []
    for index, item in enumerate(returned):
        artifact = deepcopy(item)
        asked = requested[index] if index < len(requested) else {}
        url = asked.get("url") if isinstance(asked, dict) else None
        if isinstance(url, dict) and isinstance(url.get("$value_ref"), str):
            origin = (await runtime.store.get_record(url["$value_ref"]))["provenance"]
            artifact["attachment_id"] = origin.get("attachment_id")
            artifact["filename"] = origin.get("filename")
        if isinstance(asked, dict) and asked.get("role"):
            artifact["role"] = asked["role"]
        artifacts.append(artifact)
    return artifacts


async def _report_output(runtime, output):
    record = await required_live_record(runtime, "render_report", "result", "task")
    body = captured_body(record)
    formats = as_object(body.get("formats"), "$.formats")
    if not formats or any(
        not isinstance(value, dict) or value.get("status") != "ready"
        for value in formats.values()
    ):
        raise ValueReferenceError("research_artifact_not_ready", "$.formats")
    artifacts = {
        item["provenance"].get("format"): captured_body(item)
        for item in await live_records(runtime, "render_report", "artifact", "task")
        if item["provenance"].get("tool_call_id")
        == record["provenance"].get("tool_call_id")
    }
    output["formats"] = {}
    for format_name in formats:
        artifact = artifacts.get(format_name)
        if not artifact or artifact.get("status") != "ready":
            raise ValueReferenceError(
                "research_artifact_not_ready", f"$.formats.{format_name}"
            )
        output["formats"][format_name] = artifact_fields(
            artifact,
            ARTIFACT_FIELDS + ("status", "size_bytes"),
            f"$.formats.{format_name}",
        )
    manifest = as_object(artifacts.get("manifest"), "$.manifest")
    output["manifest_attachment_id"] = required(
        manifest, "attachment_id", "$.manifest"
    )
    output["template"] = required(body, "template", "$.render_report")
    output["source_artifacts"] = await _source_artifacts(
        runtime, record, required(body, "source_artifacts", "$.render_report")
    )
    result = as_object(body.get("result"), "$.render_report.result")
    output["result_sha256"] = required(result, "sha256", "$.render_report.result")
    output.pop("facet_sha256s", None)
    for key in (
        "collection_sha256",
        "ontology_sha256",
        "fact_graph_sha256",
        "facet_sha256s",
    ):
        if key in body:
            output[key] = deepcopy(body[key])
    output.pop("calculator_sha256s", None)
    if isinstance(await read_context(runtime.agent, "calculator_result"), dict):
        output["calculator_sha256s"] = deepcopy(body.get("calculator_sha256s") or {})


def _unwrap(output):
    output = deepcopy(as_object(output, "$.output"))
    if len(output) == 1:
        [(key, inner)] = output.items()
        if key in RESEARCH_CONTEXT_KEYS and isinstance(inner, dict):
            output = inner
    return output


def drop_bound_output(runtime, output):
    output = _unwrap(output)
    for field in BOUND_OUTPUT_FIELDS.get(current_task_type(runtime.agent), ()):
        output.pop(field, None)
    return output


async def bind_research_output(runtime, output):
    output = _unwrap(output)
    task_type = current_task_type(runtime.agent)
    # A publication card is the item answer itself, without a status envelope.
    if output.get("status") != "ok" and task_type != "news_broad_card":
        return output
    if task_type == "knowledge_design_ontology":
        await bind_ontology_output(runtime, output)
    elif task_type == "knowledge_analyze_collection":
        await bind_analysis_output(runtime, output)
    elif task_type == "knowledge_design_calculators":
        await bind_calculator_proposals(runtime, output)
    elif task_type == "knowledge_build_calculators":
        await bind_calculator_output(runtime, output)
    elif task_type in BROAD_TASK_TYPES:
        await bind_broad_output(runtime, output, task_type)
    elif task_type in {"news_broad_render_report", "knowledge_render_report"}:
        await _report_output(runtime, output)
    return output
