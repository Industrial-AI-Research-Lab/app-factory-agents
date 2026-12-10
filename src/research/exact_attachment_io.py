"""Attachment URLs signed for each call, and uploads checked against storage (ADR-0022)."""

from __future__ import annotations

import logging
from typing import Any

from storage.file_attachment_store import FileAttachmentStore
from tools import attachment_tools
from research.exact_tool_operations import UPLOAD_CHECK_FAILED
from research.reference_schema import URL_FIELDS
from tools.value_references import ValueReferenceError

logger = logging.getLogger(__name__)

NOT_UPLOADED = "ARTIFACT_NOT_UPLOADED"
_NOT_UPLOADED_BEFORE_CALL = (
    "The attachment behind this reference has no uploaded content; the upload to "
    "it did not complete. Produce the artifact again before reading it."
)
_NOT_UPLOADED_AFTER_CALL = (
    "Storage holds no object at this upload target although the tool reported "
    "one; call the tool again with the same arguments."
)


async def signed_urls(runtime, selected, resolved, path="$", field=None):
    """``resolved`` with every attachment URL reference of ``selected`` signed anew."""
    if isinstance(selected, dict) and set(selected) == {"$value_ref"}:
        if field not in URL_FIELDS:
            return resolved
        origin = (await runtime.store.get_record(selected["$value_ref"], path=path))[
            "provenance"
        ]
        if (
            origin.get("field") != "url"
            or origin.get("method") not in ("GET", "PUT")
            or not origin.get("attachment_id")
        ):
            return resolved
        return await fresh_url(
            runtime.agent, origin["attachment_id"], origin["method"], path, resolved
        )
    if isinstance(selected, dict) and isinstance(resolved, dict):
        return {
            key: (
                await signed_urls(runtime, selected[key], value, f"{path}.{key}", key)
                if key in selected
                else value
            )
            for key, value in resolved.items()
        }
    if isinstance(selected, list) and isinstance(resolved, list):
        return [
            await signed_urls(runtime, item, value, f"{path}[{index}]", field)
            for index, (item, value) in enumerate(zip(selected, resolved))
        ]
    return resolved


async def confirm_upload(runtime, attachment_id: str, path: str) -> None:
    """Raise unless storage holds the object; record its size on the attachment.
    A storage error is UPLOAD_CHECK_FAILED: the call already ran."""
    io = _attachment_io(getattr(runtime, "agent", None))
    if io is None:
        logger.warning(
            "[VALUE_REF] attachment_id=%s path=%s — no attachment storage; upload not confirmed",
            attachment_id,
            path,
        )
        return
    context = runtime.agent.shared_context
    store = FileAttachmentStore(*io)
    scope = {"tenant_id": context.tenant_id, "project_id": context.project_id}
    try:
        row = await store.get_user_attachment(**scope, attachment_id=attachment_id)
        head = (
            await io[1].head_blob(row["object_key"])
            if row and row.get("object_key")
            else None
        )
    except Exception as error:
        logger.warning(
            "[VALUE_REF] attachment_id=%s path=%s — upload check failed: %s",
            attachment_id,
            path,
            error,
        )
        raise ValueReferenceError(UPLOAD_CHECK_FAILED, path) from error
    if head is None:
        raise ValueReferenceError(NOT_UPLOADED, path, _NOT_UPLOADED_AFTER_CALL)
    size = head.get("ContentLength")
    if isinstance(size, int) and not isinstance(size, bool):
        await store.update_user_attachment_size(
            **scope, attachment_id=attachment_id, size_bytes=size
        )


async def fresh_url(
    agent, attachment_id: str, method: str, path: str, captured: Any = None
) -> Any:
    """A GET or PUT URL for the attachment signed now. Without attachment
    storage the captured URL is sent instead; with none, the call is refused."""
    io = _attachment_io(agent)
    if io is None:
        logger.warning(
            "[VALUE_REF] attachment_id=%s path=%s — no attachment storage; %s",
            attachment_id,
            path,
            "captured URL sent" if captured is not None else "not signed",
        )
        if captured is None:
            raise ValueReferenceError("attachment_presign_failed", path)
        return captured
    context = agent.shared_context
    signer = (
        attachment_tools.attachment_presign_get
        if method == "GET"
        else attachment_tools.presign_existing_put
    )
    signed = await signer(
        *io, context.project_id, context.tenant_id, {"attachment_id": attachment_id}
    )
    if signed.get("status") == "success" and isinstance(signed.get("url"), str):
        return signed["url"]
    if signed.get("code") == NOT_UPLOADED:
        raise ValueReferenceError(NOT_UPLOADED, path, _NOT_UPLOADED_BEFORE_CALL)
    logger.warning(
        "[VALUE_REF] attachment_id=%s path=%s method=%s — not signed: %s",
        attachment_id,
        path,
        method,
        signed.get("error"),
    )
    raise ValueReferenceError("attachment_presign_failed", path)


def _attachment_io(agent):
    executor = getattr(agent, "mcp_executor", None)
    storage = getattr(executor, "storage", None)
    blobs = getattr(executor, "file_blob_store", None)
    return None if storage is None or blobs is None else (storage, blobs)
