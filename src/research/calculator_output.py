import json
import logging
import math
import re

from research.calculator_bindings import collection_pins
from research.output_records import artifact_fields, captured_body, live_records
from research.context_access import approved_output, as_object, read_context, text
from storage.tool_value_store import ValueReferenceError

logger = logging.getLogger(__name__)

CALCULATOR_ID = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
BUNDLE_FIELDS = (
    "attachment_id", "filename", "sha256", "calculator_id", "row_counts",
    "sample_count", "ontology_sha256", "collection_sha256",
)


def _items(output, key):
    items = output.get(key)
    if not isinstance(items, list):
        raise ValueReferenceError("invalid_research_context", f"$.{key}")
    return items


def _calculator_id(value, path):
    if not isinstance(value, str) or not CALCULATOR_ID.fullmatch(value):
        raise ValueReferenceError("invalid_research_context", path)
    return value


async def _observed_rows(runtime):
    rows = {}
    for record in await live_records(
        runtime, "query_collection", "result", scope="task"
    ):
        for row in captured_body(record).get("rows") or []:
            if isinstance(row, dict) and isinstance(row.get("observation_id"), str):
                rows.setdefault(row["observation_id"], {}).update(row)
    return rows


def _json_field(row, key, path):
    try:
        return json.loads(row[key])
    except (TypeError, ValueError):
        raise ValueReferenceError("invalid_research_context", path) from None


def _bind_evidence_claim(task_id, claim, observed, path):
    if not isinstance(claim, dict):
        raise ValueReferenceError("missing_research_artifact", path)
    cited = claim.get("observation_id")
    if not isinstance(cited, str) or cited not in observed:
        raise ValueReferenceError("missing_research_artifact", path)
    captured = observed[cited]
    if "value_json" not in captured:
        raise ValueReferenceError("missing_research_artifact", path)
    value = _json_field(captured, "value_json", path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueReferenceError("invalid_research_context", path)
    try:
        # math.isfinite() converts its argument to float first; an int too
        # large for that raises OverflowError instead of returning a value.
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueReferenceError("invalid_research_context", path)
    claim["value"] = value

    def _log_model_value_kept(field):
        logger.warning(
            "[CALCULATOR] task_id=%s observation_id=%s field=%s — captured row lacks the column, model value kept",
            task_id, cited, field,
        )

    if "unit" in captured:
        claim["unit"] = captured["unit"] or None
    else:
        _log_model_value_kept("unit")
    if "conditions_json" in captured:
        conditions = _json_field(captured, "conditions_json", path)
        if not isinstance(conditions, dict):
            raise ValueReferenceError("invalid_research_context", path)
        claim["conditions"] = conditions
    else:
        _log_model_value_kept("conditions_json")
    if "subject_label" in captured:
        claim["subject_label"] = captured["subject_label"]
    else:
        _log_model_value_kept("subject_label")


async def bind_calculator_proposals(runtime, output):
    collection_sha256, ontology_sha256 = await collection_pins(runtime.agent)
    output["collection_sha256"] = collection_sha256
    observed = await _observed_rows(runtime)
    seen = set()
    for index, item in enumerate(_items(output, "proposals")):
        path = f"$.proposals[{index}]"
        spec = as_object(as_object(item, path).get("spec"), f"{path}.spec")
        calculator_id = _calculator_id(spec.get("calculator_id"), f"{path}.spec.calculator_id")
        if calculator_id in seen:
            raise ValueReferenceError("invalid_research_context", f"{path}.spec.calculator_id")
        seen.add(calculator_id)
        spec["ontology_sha256"] = ontology_sha256
        spec["collection_sha256"] = collection_sha256
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueReferenceError("invalid_research_context", f"{path}.evidence")
        for claim in evidence:
            _bind_evidence_claim(runtime.task_id, claim, observed, f"{path}.evidence")
    output.setdefault("gaps", [])
    output.setdefault("limitations", [])


def _approved_ids(approved):
    ids = set()
    for item in approved.get("proposals") or []:
        spec = item.get("spec") if isinstance(item, dict) else None
        if isinstance(spec, dict) and isinstance(spec.get("calculator_id"), str):
            ids.add(spec["calculator_id"])
    return ids


def _rejected(output, approved_ids, captured_ids):
    items = output.get("rejected")
    if items is None:
        items = []
    elif not isinstance(items, list):
        raise ValueReferenceError("invalid_research_context", "$.rejected")
    rows = []
    seen = set()
    for index, item in enumerate(items):
        path = f"$.rejected[{index}]"
        item = as_object(item, path)
        calculator_id = _calculator_id(item.get("calculator_id"), f"{path}.calculator_id")
        # Catches a captured id whether the model listed it in `calculators`
        # or silently dropped it there — either way it was not truly rejected.
        if (
            calculator_id not in approved_ids
            or calculator_id in captured_ids
            or calculator_id in seen
        ):
            raise ValueReferenceError("invalid_research_context", f"{path}.calculator_id")
        seen.add(calculator_id)
        rows.append({
            "calculator_id": calculator_id,
            "code": text(item, "code", path),
            "message": text(item, "message", path),
        })
    return rows


async def bind_calculator_output(runtime, output):
    approved = approved_output(await read_context(runtime.agent, "workflow_approval"), "approve_calculators")
    approved_ids = _approved_ids(approved)
    collection_sha256, _ = await collection_pins(runtime.agent)
    output["collection_sha256"] = collection_sha256
    artifacts = {
        record["value"]["attachment_id"]: captured_body(record)
        for record in await live_records(
            runtime, "validate_calculator_spec", "artifact", scope="task"
        )
    }
    captured_ids = {
        body["calculator_id"] for body in artifacts.values()
        if isinstance(body.get("calculator_id"), str)
    }
    built = []
    for index, item in enumerate(_items(output, "calculators")):
        path = f"$.calculators[{index}]"
        attachment_id = as_object(item, path).get("attachment_id")
        artifact = artifacts.get(attachment_id) if isinstance(attachment_id, str) else None
        if artifact is None:
            raise ValueReferenceError("missing_research_artifact", f"{path}.attachment_id")
        if artifact.get("collection_sha256") != collection_sha256:
            raise ValueReferenceError("research_context_mismatch", f"{path}.collection_sha256")
        row = artifact_fields(artifact, BUNDLE_FIELDS, path)
        if row["calculator_id"] not in approved_ids or any(b["calculator_id"] == row["calculator_id"] for b in built):
            raise ValueReferenceError("invalid_research_context", f"{path}.calculator_id")
        built.append(row)
    built_ids = {row["calculator_id"] for row in built}
    rejected = _rejected(output, approved_ids, captured_ids)
    if built_ids | {row["calculator_id"] for row in rejected} != approved_ids:
        raise ValueReferenceError("research_context_mismatch", "$.calculators")
    output["calculators"] = built
    output["rejected"] = rejected
    output["calculator_sha256s"] = {row["calculator_id"]: row["sha256"] for row in built}
    output.setdefault("limitations", [])
