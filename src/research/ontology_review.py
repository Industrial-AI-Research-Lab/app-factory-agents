import json
import logging
from copy import deepcopy

logger = logging.getLogger(__name__)

REFERENCE_KEYS = (
    "attachment_id",
    "filename",
    "ontology_id",
    "version",
    "base_version",
    "sha256",
)
MAX_ONTOLOGY_BYTES = 5 * 1024 * 1024
ONTOLOGY_READ_FAILURES = {
    "storage_not_configured": (503, "Object storage is not configured"),
    "not_found": (404, "Ontology attachment unavailable"),
    "empty": (404, "Ontology attachment unavailable"),
    "too_large": (422, "Ontology artifact too large"),
}


def ontology_reference(data):
    if data.get("gate_node_id") != "approve_ontology":
        return None
    output = (data.get("agent_result") or {}).get("output")
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except (ValueError, TypeError):
            output = None
    custom = (data.get("context_snapshot") or {}).get("custom") or {}
    result = (
        output
        if isinstance(output, dict) and "ontology" in output
        else custom.get("ontology_result")
    )
    return result.get("ontology") if isinstance(result, dict) else None


def preserve_ontology_history(previous, current):
    reference = ontology_reference(previous)
    if not isinstance(reference, dict) or not all(
        key in reference for key in REFERENCE_KEYS
    ):
        if previous.get("gate_node_id") == "approve_ontology":
            logger.warning(
                "[APPROVAL] approval_id=%s — previous ontology reference unavailable",
                previous.get("approval_id"),
            )
        return
    history = deepcopy(previous.get("ontology_history") or [])
    if not any(item.get("sha256") == reference["sha256"] for item in history):
        history.append({key: reference[key] for key in REFERENCE_KEYS})
    current["ontology_history"] = history


def validate_selection(document, reference, review):
    from fastapi import HTTPException

    if not isinstance(review, dict) or set(review) != {
        "ontology_id",
        "version",
        "sha256",
        "selected_elements",
    }:
        raise HTTPException(status_code=422, detail="Invalid ontology review")
    if any(
        review.get(key) != reference.get(key)
        for key in ("ontology_id", "version", "sha256")
    ):
        raise HTTPException(status_code=409, detail="Ontology review revision changed")
    if any(
        document.get(key) != reference.get(key) for key in ("ontology_id", "version")
    ):
        raise HTTPException(
            status_code=409, detail="Ontology artifact revision changed"
        )
    selected = review.get("selected_elements")
    if not isinstance(selected, list) or len(selected) > 100:
        raise HTTPException(status_code=422, detail="Invalid selected elements")
    available = {
        (kind, item["id"])
        for kind, field in (
            ("entity", "entity_types"),
            ("relation", "relation_types"),
            ("observation", "observation_types"),
        )
        for item in document.get(field, [])
    }
    seen = set()
    for item in selected:
        if not isinstance(item, dict) or set(item) != {"kind", "id"}:
            raise HTTPException(status_code=422, detail="Invalid selected element")
        kind, identifier = item["kind"], item["id"]
        if not isinstance(kind, str) or not isinstance(identifier, str):
            raise HTTPException(status_code=422, detail="Invalid selected element")
        pair = kind, identifier
        if pair not in available or pair in seen:
            raise HTTPException(
                status_code=422, detail="Unknown or duplicate selected element"
            )
        seen.add(pair)
    return review


async def validate_review_feedback(
    storage, project_id, data, interaction, expected_data, feedback
):
    import hashlib

    from fastapi import HTTPException

    from storage.attachment_bytes import AttachmentReadError, read_attachment_bytes

    if not isinstance(interaction, dict) or "ontology_review" not in interaction:
        return feedback
    reference = ontology_reference(data)
    if not isinstance(expected_data, dict) or not isinstance(reference, dict):
        raise HTTPException(
            status_code=409, detail="Ontology review requires current approval data"
        )
    project = await storage.load_project(project_id)
    try:
        raw = await read_attachment_bytes(
            storage,
            tenant_id=(project or {}).get("tenant_id"),
            project_id=project_id,
            attachment_id=reference.get("attachment_id"),
            max_bytes=MAX_ONTOLOGY_BYTES,
        )
    except AttachmentReadError as exc:
        status_code, detail = ONTOLOGY_READ_FAILURES[exc.reason]
        raise HTTPException(status_code=status_code, detail=detail) from exc
    if hashlib.sha256(raw).hexdigest() != reference.get("sha256"):
        raise HTTPException(status_code=409, detail="Ontology checksum mismatch")
    try:
        document = json.loads(raw.decode("utf-8"))
        if not isinstance(document, dict):
            raise TypeError("Expected object")
        review = validate_selection(document, reference, interaction["ontology_review"])
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            status_code=422, detail="Invalid ontology artifact"
        ) from exc
    logger.info(
        "[APPROVAL] project_id=%s version=%s selected_count=%s — ontology feedback validated",
        project_id,
        reference["version"],
        len(review["selected_elements"]),
    )
    return (
        feedback
        + "\n\nOntology review context:\n"
        + json.dumps(review, ensure_ascii=False)
    )
