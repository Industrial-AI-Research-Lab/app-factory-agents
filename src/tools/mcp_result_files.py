"""The model gets an attachment id, name, type and size in place of the bytes; it
can open the attachment with the attachment tools like any uploaded file."""

from __future__ import annotations

import base64
import binascii
import logging
import mimetypes
import re
import uuid
from typing import Any, Dict, Optional

from storage.attachment_source import ATTACHMENT_SOURCE_AGENT
from storage.file_attachment_store import FileAttachmentStore
from storage.file_blob_store import presigned_tool_object_key

logger = logging.getLogger(__name__)

_RESULT_DIRECTORY = "mcp_results"
_UNSAFE_NAME = re.compile(r"[^a-zA-Z0-9_.-]+")


async def store_result_files(
    result: Dict[str, Any],
    *,
    attachments: FileAttachmentStore,
    tenant_id: Optional[str],
    project_id: str,
    tool_id: str,
) -> Dict[str, Any]:
    files = result.get("files")
    if not isinstance(files, list) or not files:
        return result
    stored = [
        await _store_one(entry, index, attachments, tenant_id, project_id, tool_id)
        for index, entry in enumerate(files, start=1)
    ]
    return {**result, "files": stored}


async def _store_one(
    entry: Any,
    index: int,
    attachments: FileAttachmentStore,
    tenant_id: Optional[str],
    project_id: str,
    tool_id: str,
) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        return {"kind": "unknown", "error": "not stored: malformed content block"}
    kind = entry.get("kind") or "file"
    mime_type = entry.get("mime_type")
    if not isinstance(mime_type, str) or not mime_type:
        mime_type = "application/octet-stream"
    try:
        data = base64.b64decode(entry.get("data") or "", validate=True)
    except (binascii.Error, ValueError, TypeError):
        data = None
    if not data:
        return _not_stored(
            kind, mime_type, None, "content is not valid base64", tool_id
        )
    if not tenant_id:
        return _not_stored(
            kind, mime_type, len(data), "the project has no tenant", tool_id
        )
    if not attachments.blob_store.is_configured():
        return _not_stored(
            kind, mime_type, len(data), "object storage is not configured", tool_id
        )
    stem = _UNSAFE_NAME.sub("_", tool_id).strip("_") or "mcp"
    filename = f"{stem}_{index}{mimetypes.guess_extension(mime_type) or '.bin'}"
    object_key = presigned_tool_object_key(
        tenant_id, project_id, _RESULT_DIRECTORY, f"{uuid.uuid4().hex}_{filename}"
    )
    try:
        await attachments.blob_store.put_blob(
            object_key, data, mime_type, filename=filename
        )
        record = await attachments.create_user_attachment(
            tenant_id=tenant_id,
            project_id=project_id,
            filename=filename,
            content_type=mime_type,
            object_key=object_key,
            source=ATTACHMENT_SOURCE_AGENT,
            size_bytes=len(data),
        )
    except Exception as exc:
        logger.error(
            "[MCP_FILES] tool=%s project=%s object_key=%s store failed: %s",
            tool_id,
            project_id,
            object_key,
            exc,
        )
        return _not_stored(kind, mime_type, len(data), "saving it failed", tool_id)
    logger.info(
        "[MCP_FILES] tool=%s project=%s attachment=%s bytes=%d — stored",
        tool_id,
        project_id,
        record["_id"],
        len(data),
    )
    return {
        "kind": kind,
        "attachment_id": record["_id"],
        "filename": filename,
        "mime_type": mime_type,
        "size_bytes": len(data),
    }


def _not_stored(
    kind: str,
    mime_type: str,
    size_bytes: Optional[int],
    reason: str,
    tool_id: str,
) -> Dict[str, Any]:
    logger.warning(
        "[MCP_FILES] tool=%s kind=%s — binary content dropped: %s",
        tool_id,
        kind,
        reason,
    )
    entry: Dict[str, Any] = {
        "kind": kind,
        "mime_type": mime_type,
        "error": f"not stored: {reason}",
    }
    if size_bytes is not None:
        entry["size_bytes"] = size_bytes
    return entry
