from __future__ import annotations

import asyncio
import logging
import mimetypes
import posixpath
from uuid import uuid4

from storage.attachment_source import ATTACHMENT_SOURCE_AGENT
from storage.file_attachment_store import FileAttachmentStore
from storage.file_blob_store import attachment_object_key
from storage.file_upload_validation import (
    FileUploadError,
    load_limits,
    sanitize_filename,
    validate_batch,
)

logger = logging.getLogger(__name__)

TOOL_ID = "attachment_upload_from_sandbox"
_CLEANUP_TIMEOUT_SECONDS = 3


def _unavailable(project_id: str, reason: str, error: Exception | None = None) -> dict:
    logger.warning(
        "[ATTACH] project=%s sandbox upload unavailable: %s (error=%s)",
        project_id,
        reason,
        type(error).__name__ if error else None,
    )
    return {"status": "error", "error": f"{TOOL_ID}: {reason}", "error_type": "unavailable"}


async def _read_file(container_manager, project_id: str, path: str, max_bytes: int) -> bytearray:
    stream = await container_manager.open_workspace_file(project_id, path)
    data = bytearray()
    try:
        if stream.size is not None and stream.size > max_bytes:
            raise FileUploadError(f"file too large (max {max_bytes} bytes)")
        async for chunk in stream.chunks:
            if len(data) + len(chunk) > max_bytes:
                raise FileUploadError(f"file too large (max {max_bytes} bytes)")
            data.extend(chunk)
        if stream.size is not None and len(data) != stream.size:
            raise OSError("sandbox file stream did not match its reported length")
        return data
    finally:
        await stream.close()


async def _remove_incomplete_upload(
    store, attachment_id, object_key, project_id, tenant_id, *, metadata_attempted: bool
):
    try:
        async with asyncio.timeout(_CLEANUP_TIMEOUT_SECONDS):
            if metadata_attempted:
                removed = await store.user_attachments.delete_one(
                    {"_id": attachment_id, "project_id": project_id, "tenant_id": tenant_id}
                )
                if removed.deleted_count != 1:
                    logger.warning(
                        "[ATTACH] project=%s attachment=%s — kept blob because metadata could still arrive",
                        project_id,
                        attachment_id,
                    )
                    return
            await store.blob_store.delete_keys([object_key])
    except Exception as exc:
        logger.warning(
            "[ATTACH] project=%s attachment=%s cleanup failed: %s",
            project_id,
            attachment_id,
            type(exc).__name__,
        )


async def upload_from_sandbox(storage, blob_store, container_manager, project_id, tenant_id, params):
    if not storage or not project_id or not tenant_id:
        return _unavailable(project_id, "project attachment scope unavailable")
    if not container_manager or not blob_store.is_configured():
        return _unavailable(project_id, "sandbox or object storage unavailable")

    params = params or {}
    path = params.get("path")
    if not isinstance(path, str) or not path.strip():
        return {"status": "error", "error": f"{TOOL_ID}: workspace file path is required"}
    filename = params.get("filename") or posixpath.basename(path)
    content_type = params.get("content_type")
    if not isinstance(filename, str) or (content_type is not None and not isinstance(content_type, str)):
        return {"status": "error", "error": f"{TOOL_ID}: filename and content type must be strings"}

    try:
        filename = sanitize_filename(filename)
        content_type = content_type or mimetypes.guess_type(filename)[0] or ""
        limits = load_limits()
        data = await _read_file(container_manager, project_id, path, limits.max_bytes)
        (item,) = validate_batch(
            [{"filename": filename, "content_type": content_type, "data": data}], limits
        )
    except FileUploadError as exc:
        return {"status": "error", "error": f"{TOOL_ID}: {exc}"}
    except (FileNotFoundError, ValueError):
        return {"status": "error", "error": f"{TOOL_ID}: file must exist inside the workspace"}
    except Exception as exc:
        return _unavailable(project_id, "failed to read workspace file", exc)

    store = FileAttachmentStore(storage, blob_store)
    attachment_id = uuid4().hex
    object_key = attachment_object_key(tenant_id, project_id, attachment_id)
    metadata_attempted = False
    try:
        await blob_store.put_blob(
            object_key, bytes(item["data"]), item["content_type"], filename=item["filename"]
        )
        metadata_attempted = True
        await store.create_user_attachment(
            tenant_id=tenant_id,
            project_id=project_id,
            filename=item["filename"],
            content_type=item["content_type"],
            object_key=object_key,
            source=ATTACHMENT_SOURCE_AGENT,
            size_bytes=item["size_bytes"],
            attachment_id=attachment_id,
        )
    except asyncio.CancelledError:
        await _remove_incomplete_upload(
            store, attachment_id, object_key, project_id, tenant_id, metadata_attempted=metadata_attempted
        )
        raise
    except Exception as exc:
        await _remove_incomplete_upload(
            store, attachment_id, object_key, project_id, tenant_id, metadata_attempted=metadata_attempted
        )
        return _unavailable(project_id, "failed to store attachment", exc)

    return {
        "status": "success",
        "attachment_id": attachment_id,
        "filename": item["filename"],
        "content_type": item["content_type"],
        "size_bytes": item["size_bytes"],
    }
