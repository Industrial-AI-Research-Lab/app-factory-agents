from __future__ import annotations

import posixpath
import re
import uuid
from typing import Any, Dict, NamedTuple, Optional

from sandbox.opensandbox.session import TOOL_RESULTS_DIR, WORKDIR
from storage.archive_store import (
    apply_compact_signal_fields,
    dominant_text_field,
    head_tail_preview,
    json_bytes,
)

TOOL_RESULTS_ABSOLUTE_DIR = f"{WORKDIR}/{TOOL_RESULTS_DIR}"

# Small metadata of an MCP result that the agent still needs once the bulk is in
# a file: the attachments its binary blocks became and the links it can pass on.
_KEPT_MCP_FIELDS = ("files", "resource_links")
# How much of a result, besides the field saved in its file, the preview keeps.
_KEPT_FIELDS_MAX_BYTES = 2048
# A result with a field named like one of the preview's own is saved whole: beside
# the preview it would overwrite the preview's field, and left out it would be lost.
_PLACEHOLDER_FIELDS = ("kind", "path", "size_bytes", "preview", "note")
_MAX_NAME_LENGTH = 100
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")
_JSON_START = re.compile(r"\s*[\[{]")


class ResultFile(NamedTuple):
    path: str
    content: bytes
    # The result field the file holds; None when it holds the whole result.
    field: Optional[str]


def in_tool_results(path: str) -> bool:
    """Whether a workdir-relative or absolute sandbox path is in the results folder."""
    resolved = posixpath.normpath(posixpath.join(WORKDIR, path or "."))
    return resolved == TOOL_RESULTS_ABSOLUTE_DIR or resolved.startswith(TOOL_RESULTS_ABSOLUTE_DIR + "/")


SAVED_RESULT_FIELDS = ("saved_as", "kind", "path")


def saved_result_path(result: Dict[str, Any]) -> Optional[str]:
    """The results-folder file a journaled tool result was saved as, if any. A
    read preview also has a ``path``, but it names the agent's own file."""
    path = result.get("saved_as")
    if path is None and result.get("kind") == "sandbox_file":
        path = result.get("path")
    if isinstance(path, str) and path.startswith(TOOL_RESULTS_DIR + "/") and in_tool_results(path):
        return path
    return None


def result_file_path(tool: Optional[str], call_id: Optional[str], extension: str) -> str:
    name = _safe_name(tool) or "tool"
    call = _safe_name(call_id) or uuid.uuid4().hex[:12]
    return f"{TOOL_RESULTS_DIR}/{name}-{call}{extension}"


def mcp_result_file(
    tool: Optional[str], call_id: Optional[str], result: Dict[str, Any]
) -> Optional[ResultFile]:
    """The file a script reads: exactly the ``data`` the agent sees, never the
    ``{status, data}`` wrapper; the text when there is no ``data``."""
    data = result.get("data")
    if isinstance(data, (dict, list)):
        return ResultFile(result_file_path(tool, call_id, ".json"), json_bytes(data), "data")
    text = result.get("text")
    if isinstance(text, str) and text:
        return _text_file(tool, call_id, text, "text")
    return None


def oversized_result_file(
    tool: Optional[str],
    call_id: Optional[str],
    result: Dict[str, Any],
    size: int,
    *,
    whole: Optional[bytes] = None,
) -> ResultFile:
    """``whole``, when given, is ``result`` already serialized, reused so a
    many-megabyte result is not encoded twice. The dominant field is saved alone
    only when the preview can carry the other fields whole."""
    field = dominant_text_field(result, size)
    if field is not None and _fields_beside(result, field) is not None:
        return _text_file(tool, call_id, result[field], field)
    content = whole if whole is not None else json_bytes(result)
    return ResultFile(result_file_path(tool, call_id, ".json"), content, None)


def saved_result(result: Dict[str, Any], file: ResultFile) -> Dict[str, Any]:
    return {**result, "saved_as": file.path, "saved_bytes": len(file.content)}


def sandbox_file_placeholder(result: Dict[str, Any], file: ResultFile) -> Dict[str, Any]:
    size = len(file.content)
    out: Dict[str, Any] = {
        "status": "success",
        "kind": "sandbox_file",
        "path": file.path,
        "size_bytes": size,
        "preview": head_tail_preview(file.content, size, where=f"in {file.path}"),
        "note": _note(file),
    }
    apply_compact_signal_fields(result, out, where=f"in {file.path}")
    if file.field is None:
        return out
    beside = _fields_beside(result, file.field)
    if beside is not None:
        out.update(beside)
        return out
    for key in _KEPT_MCP_FIELDS:
        if key in result:
            out[key] = result[key]
    text = result.get("text")
    if file.field != "text" and isinstance(text, str) and text:
        out["text"] = _clip(text)
    return out


def _fields_beside(result: Dict[str, Any], field: str) -> Optional[Dict[str, Any]]:
    rest = {key: value for key, value in result.items() if key != field}
    if any(key in rest for key in _PLACEHOLDER_FIELDS):
        return None
    return rest if len(json_bytes(rest)) <= _KEPT_FIELDS_MAX_BYTES else None


def _text_file(tool: Optional[str], call_id: Optional[str], text: str, field: str) -> ResultFile:
    extension = ".json" if _looks_like_json(text) else ".txt"
    return ResultFile(
        result_file_path(tool, call_id, extension),
        text.encode("utf-8", errors="replace"),
        field,
    )


def _looks_like_json(text: str) -> bool:
    # Only names the file: parsing a many-megabyte text just to pick an
    # extension would build the whole object tree in backend memory.
    if not _JSON_START.match(text):
        return False
    end = len(text) - 1
    while end >= 0 and text[end].isspace():
        end -= 1
    return end >= 0 and text[end] in "]}"


def _note(file: ResultFile) -> str:
    if file.field is None:
        held = "This whole result is saved as JSON"
    elif file.field == "text":
        held = "The text of this result is saved in full"
    else:
        held = f"The `{file.field}` of this result is saved in full"
    note = (
        f"{held} in the sandbox file `path`; `preview` shows its start and end. Work "
        "with the file in bash (jq, python, head, grep) or read a line range of it, "
        "instead of copying its content by hand."
    )
    if file.path.endswith(".json"):
        note += f' To pass it to an MCP tool as is, write {{"$file": "{file.path}"}} where the value goes.'
    return note


def _clip(text: str) -> str:
    clipped = text[:_KEPT_FIELDS_MAX_BYTES].encode("utf-8", errors="replace")[:_KEPT_FIELDS_MAX_BYTES]
    if len(clipped) == len(text.encode("utf-8", errors="replace")):
        return text
    return clipped.decode("utf-8", errors="ignore") + " ...[truncated]"


def _safe_name(value: Optional[str]) -> str:
    return _UNSAFE_NAME_CHARS.sub("_", str(value or "")).strip("._")[:_MAX_NAME_LENGTH]
