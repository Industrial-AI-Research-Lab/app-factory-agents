"""A binary block must never reach the model as text: base64 costs a token per
few bytes and the model cannot read it."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_BINARY_BLOCK_KINDS = ("image", "audio")


def block_dicts(blocks: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for block in blocks if isinstance(blocks, list) else []:
        if isinstance(block, dict):
            out.append(block)
        elif hasattr(block, "model_dump"):
            out.append(block.model_dump(mode="json", by_alias=True, exclude_none=True))
    return out


def split_blocks(
    blocks: List[Dict[str, Any]],
) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    texts: List[str] = []
    files: List[Dict[str, Any]] = []
    links: List[Dict[str, Any]] = []
    # The plain-http path hands over raw JSON without schema validation, so a
    # field of the wrong type is a malformed block to drop, not a crash.
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if isinstance(text, str):
                texts.append(text)
            else:
                _drop(kind, f"text is {type(text).__name__}, not str")
        elif kind == "resource_link":
            links.append(_resource_link(block))
        elif kind == "resource":
            resource = block.get("resource")
            if not isinstance(resource, dict):
                _drop(kind, f"resource is {type(resource).__name__}, not an object")
            elif isinstance(resource.get("text"), str):
                texts.append(resource["text"])
            else:
                files.append(
                    _file(
                        "resource",
                        resource.get("mimeType"),
                        resource.get("blob"),
                        resource.get("uri"),
                    )
                )
        elif kind in _BINARY_BLOCK_KINDS:
            files.append(_file(kind, block.get("mimeType"), block.get("data"), None))
        else:
            _drop(kind, "unknown to AppFactory")
    return texts, files, links


def _drop(kind: Any, reason: str) -> None:
    logger.warning("[EXTERNAL_MCP] content block type=%r dropped — %s", kind, reason)


def assemble_result(
    status: Dict[str, Any],
    texts: List[str],
    files: List[Dict[str, Any]],
    links: List[Dict[str, Any]],
    structured: Any,
) -> Dict[str, Any]:
    """Drops ``text`` only when it parses to exactly ``data``."""
    out = dict(status)
    text = "\n".join(texts).strip()
    # Text that happens to be JSON stays text: parsed into `data` beside it, it would
    # double the payload; parsed in its place, it would re-encode the server's answer.
    if isinstance(structured, (dict, list)):
        out["data"] = structured
        if text and _json_or_none(text) != structured:
            out["text"] = text
    elif text:
        out["text"] = text
    if files:
        out["files"] = files
    if links:
        out["resource_links"] = links
    return out


def _json_or_none(text: str) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _file(
    kind: str, mime_type: Optional[str], data: Any, uri: Optional[str]
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "kind": kind,
        "mime_type": mime_type or "application/octet-stream",
        "data": data,
    }
    if uri:
        entry["uri"] = uri
    return entry


def _resource_link(block: Dict[str, Any]) -> Dict[str, Any]:
    fields = {
        "uri": block.get("uri"),
        "name": block.get("name"),
        "mime_type": block.get("mimeType"),
        "size_bytes": block.get("size"),
        "description": block.get("description"),
    }
    return {key: value for key, value in fields.items() if value is not None}
