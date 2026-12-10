from copy import deepcopy

from research.output_records import (
    ARTIFACT_FIELDS,
    artifact_fields,
    captured_body,
    required_live_record,
    producer_arguments,
)
from research.context_access import as_object, read_context, required


async def final_output(runtime, output, brief, snapshot, operation):
    output["brief"] = deepcopy(brief)
    output["snapshot"] = deepcopy(snapshot)
    review = as_object(await read_context(runtime.agent, "web_review"), "$.web_review")
    output["reviewer_findings"] = required(review, "findings", "$.web_review")
    record = await required_live_record(runtime, operation, "artifact", "task")
    # Agents restate the finalized decisions in shorthand ({source_id, decision}),
    # so the phase output repeats the arguments the finalizer actually accepted.
    finalized = await producer_arguments(runtime, operation, record)
    output["decisions"] = deepcopy(
        as_object(finalized.get("decisions"), f"$.{operation}.decisions")
    )
    critique = deepcopy(as_object(finalized.get("critique"), f"$.{operation}.critique"))
    for field in ("date_assessments", "reviewed_events"):
        critique[field] = required(review, field, "$.web_review")
    output["critique"] = critique
    artifact = captured_body(record)
    output["final_result"] = artifact_fields(
        artifact,
        ARTIFACT_FIELDS + ("publication_count", "event_count", "request_id"),
        "$.final_result",
    )
    report = output.get("report_data")
    if isinstance(report, dict):
        report.update(
            project_id=runtime.store.scope["project_id"],
            run_id=runtime.store.scope["run_id"],
            result_id=output["final_result"]["attachment_id"],
        )
        version = report.get("result_version")
        if not isinstance(version, str) or not version.strip():
            report["result_version"] = "1"
        if isinstance(report.get("metadata"), dict):
            for field in ("publication_count", "event_count"):
                report["metadata"][field] = output["final_result"][field]
