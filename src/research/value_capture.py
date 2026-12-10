import json
import logging
import re
from copy import deepcopy

from research.exact_attachment_io import confirm_upload
from research.exact_tool_operations import (
    UNRECORDABLE_RESULT_CODES,
    UPLOAD_CHECK_FAILED,
)
from research.exact_tool_rejection import error_envelope
from research.broad_capture import discovery_rows
from research.tool_envelope import is_success
from tools.value_references import ValueReferenceError

logger = logging.getLogger(__name__)

ERROR_CODE = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+(?::[a-z0-9_]+)?")

ARTIFACT_OUTPUTS = {
    "index_documents": ("upload_url", "sha256"),
    "validate_ontology": ("upload_url", "sha256"),
    "validate_fact_batch": ("upload_url", "sha256"),
    "build_collection": ("upload_url", "sha256"),
    "validate_calculator_spec": ("upload_url", "sha256"),
    "query_collection": ("result_upload_url", "sha256"),
    "snapshot_web_sources": ("upload_url", "bundle_sha256"),
    "finalize_news_research": ("upload_url", "sha256"),
}
# Other operations keep failing closed on a result they cannot pair; only the
# broad operations keep it as unpaired and answer the model with the reason.
UNPAIRED_OPERATIONS = frozenset(
    {"discover_web_sources", "snapshot_web_sources", "finalize_news_research"}
)
PAIRING_CODES = frozenset(
    {"invalid_upload_reference", UPLOAD_CHECK_FAILED, *UNRECORDABLE_RESULT_CODES}
)
EVIDENCE_ROWS = {"discover_web_sources": ("candidates", "discovery_evidence")}


async def _upload_origin(runtime, upload, path):
    if not isinstance(upload, dict) or set(upload) != {"$value_ref"}:
        raise ValueReferenceError("invalid_upload_reference", path)
    record = await runtime.store.get_record(upload["$value_ref"], path=path)
    origin = record["provenance"]
    if origin.get("method") != "PUT" or not all(
        isinstance(origin.get(field), str) and origin[field]
        for field in ("attachment_id", "filename")
    ):
        raise ValueReferenceError("invalid_upload_reference", path)
    return origin


async def _artifact_target(runtime, operation, arguments, body):
    upload_field, checksum_field = ARTIFACT_OUTPUTS[operation]
    upload = arguments.get(upload_field)
    if operation == "query_collection" and upload is None:
        logger.info("[VALUE_REF] operation=%s — query has no saved output", operation)
        return None
    origin = await _upload_origin(runtime, upload, f"$.{upload_field}")
    checksum = body.get(checksum_field)
    if not isinstance(checksum, str) or not checksum:
        raise ValueReferenceError("invalid_artifact_result", f"$.{checksum_field}")
    await confirm_upload(runtime, origin["attachment_id"], f"$.{upload_field}")
    return origin, checksum


async def _saved_artifact(runtime, target, body, provenance):
    origin, checksum = target
    artifact = {
        **deepcopy(body),
        "attachment_id": origin["attachment_id"],
        "filename": origin["filename"],
        "sha256": checksum,
    }
    provenance = {**provenance, "attachment_id": origin["attachment_id"]}
    reference = await runtime.store.put(artifact, {**provenance, "kind": "artifact"})
    identity = await runtime.references.project(
        {"attachment_id": origin["attachment_id"], "filename": origin["filename"]},
        provenance=provenance,
    )
    return (reference, identity), provenance


async def _report_artifacts(runtime, arguments, formats, provenance):
    if not isinstance(formats, dict):
        raise ValueReferenceError("invalid_artifact_result", "$.formats")
    projected = {}
    for format_name, metadata in formats.items():
        if not isinstance(metadata, dict):
            raise ValueReferenceError(
                "invalid_artifact_result", f"$.formats.{format_name}"
            )
        if metadata.get("status") != "ready":
            logger.warning(
                "[VALUE_REF] format=%s — report output is not uploaded", format_name
            )
            projected[format_name] = await runtime.references.project(
                metadata, provenance=provenance
            )
            continue
        target = next(
            (
                item
                for item in arguments.get("outputs", [])
                if item["format"] == format_name
            ),
            None,
        )
        if target is None or target.get("filename") != metadata.get("filename"):
            raise ValueReferenceError(
                "invalid_artifact_result", f"$.formats.{format_name}.filename"
            )
        upload_path = f"$.outputs.{format_name}.upload_url"
        origin = await _upload_origin(runtime, target.get("upload_url"), upload_path)
        if not isinstance(metadata.get("sha256"), str) or not metadata["sha256"]:
            raise ValueReferenceError(
                "invalid_artifact_result", f"$.formats.{format_name}.sha256"
            )
        await confirm_upload(runtime, origin["attachment_id"], upload_path)
        output_provenance = {
            **provenance,
            "attachment_id": origin["attachment_id"],
            "format": format_name,
        }
        # attachment_presign_put prefixes the stored name, while the renderer
        # echoes whatever filename the agent asked for.
        artifact = {
            **metadata,
            "attachment_id": origin["attachment_id"],
            "filename": origin["filename"],
        }
        reference = await runtime.store.put(
            artifact, {**output_provenance, "kind": "artifact"}
        )
        projected[format_name] = await runtime.references.project(
            metadata, provenance=output_provenance
        )
        projected[format_name]["saved_artifact"] = reference
    origin = await _upload_origin(
        runtime, arguments.get("manifest_upload_url"), "$.manifest_upload_url"
    )
    await confirm_upload(runtime, origin["attachment_id"], "$.manifest_upload_url")
    # The renderer returns successfully only after uploading its manifest.
    manifest = await runtime.store.put(
        {
            "attachment_id": origin["attachment_id"],
            "filename": origin["filename"],
            "status": "ready",
        },
        {
            **provenance,
            "kind": "artifact",
            "format": "manifest",
            "attachment_id": origin["attachment_id"],
        },
    )
    return projected, manifest


def _evidence_rows(operation, body, path):
    if operation == "discover_web_sources":
        return discovery_rows(body, path)
    return []


async def _unpaired(runtime, value, arguments, provenance, error):
    logger.warning(
        "[VALUE_REF] project_id=%s task_id=%s operation=%s code=%s path=%s"
        " — result kept as unpaired",
        runtime.store.scope["project_id"],
        provenance["task_id"],
        provenance["operation"],
        error.code,
        error.path,
    )
    await runtime.store.put(
        value,
        {
            **provenance,
            "kind": "result",
            "status": "unpaired",
            "arguments": deepcopy(arguments),
        },
    )
    return error_envelope(error, dispatched=True)


async def _failure(runtime, raw_result, body, provenance):
    # MCP servers put only public text in {"code", "message"}; free-form error
    # strings come from transports and may embed the signed URL that failed.
    inner = body.get("error") if isinstance(body, dict) else None
    error = {"code": "TOOL_RESULT_ERROR"}
    if isinstance(inner, dict) and isinstance(inner.get("code"), str):
        error = {"code": inner["code"], "message": inner.get("message")}
    elif isinstance(inner, str) and (code := ERROR_CODE.search(inner)):
        error = {"code": code.group(0)}
    elif code := ERROR_CODE.search(json.dumps(raw_result, default=str)):
        error = {"code": code.group(0)}
    failure = {"status": "error", "error": error}
    for field in ("outcome_unknown", "reason"):
        if field in raw_result:
            failure[field] = raw_result[field]
    try:
        failure["error_ref"] = await runtime.store.put(
            deepcopy(raw_result), {**provenance, "kind": "error"}
        )
    except ValueReferenceError as storage_error:
        logger.warning(
            "[VALUE_REF] operation=%s code=%s — failure diagnostics not stored",
            provenance.get("operation"),
            storage_error.code,
        )
    return failure


async def capture_research_value(runtime, operation, arguments, raw_result, provenance):
    value = deepcopy(raw_result)
    if not isinstance(value, dict):
        return await runtime.references.project(value, provenance=provenance)
    body = value.get("data", value)
    path = "$.data" if "data" in value else "$"
    if isinstance(body, (dict, list)) and "data" in value:
        value.pop("text", None)
        value.pop("content", None)
    provenance = {
        **provenance,
        "operation": operation,
        "task_id": getattr(runtime, "task_id", None),
    }
    successful = is_success(value)
    if not successful:
        logger.warning(
            "[VALUE_REF] operation=%s — failed result has no success record", operation
        )
        return await _failure(runtime, raw_result, body, provenance)
    target = None
    evidence_rows = []
    if isinstance(body, dict):
        try:
            if operation in ARTIFACT_OUTPUTS:
                target = await _artifact_target(runtime, operation, arguments, body)
            evidence_rows = _evidence_rows(operation, body, path)
        except ValueReferenceError as error:
            if operation not in UNPAIRED_OPERATIONS or error.code not in PAIRING_CODES:
                raise
            return await _unpaired(runtime, value, arguments, provenance, error)
    await runtime.store.put(
        value,
        {**provenance, "kind": "result", "arguments": deepcopy(arguments)},
    )
    artifact = None
    report = None
    if target is not None:
        artifact, provenance = await _saved_artifact(runtime, target, body, provenance)
    evidence = [
        await runtime.store.put(row, {**provenance, **row_provenance})
        for row, row_provenance in evidence_rows
    ]
    if operation == "render_report" and isinstance(body, dict):
        report = await _report_artifacts(
            runtime, arguments, body.pop("formats", None), provenance
        )
    projected = await runtime.references.project(value, provenance=provenance)
    projected_body = projected.get("data", projected)
    if artifact is not None:
        projected_body["saved_artifact"], identity = artifact
        for field, value in identity.items():
            projected_body.setdefault(field, value)
    if report is not None:
        projected_body["formats"], projected_body["manifest_artifact"] = report
    if evidence:
        rows, field = EVIDENCE_ROWS[operation]
        for row, reference in zip(projected_body[rows], evidence):
            row[field] = reference
    return projected
