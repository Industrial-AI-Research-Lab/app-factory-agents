from __future__ import annotations

import base64
import logging
import shlex
from typing import Any, Awaitable, Callable, Container, Dict, NamedTuple, Optional, Tuple

from storage.archive_store import (
    _PREVIEW_HEAD_BYTES,
    _PREVIEW_TAIL_BYTES,
    joined_preview,
    json_bytes,
)
from utils.project_paths import workspace_path

from .terminal_contract import tool_result_succeeded
from .tool_result_files import (
    ResultFile,
    mcp_result_file,
    oversized_result_file,
    sandbox_file_placeholder,
    saved_result,
)

logger = logging.getLogger(__name__)

_NOT_A_FILE_EXIT = 3


class KeptResult(NamedTuple):
    result: Any
    measured_bytes: int


async def keep_in_sandbox(
    result: Any,
    *,
    tool: Optional[str],
    call_id: Optional[str],
    is_mcp: bool,
    threshold_bytes: int,
    write: Callable[[ResultFile], Awaitable[bool]],
) -> Optional[KeptResult]:
    """What the agent and the journal get for a result kept in the sandbox. None
    when the file could not be written: the caller then takes the object-storage path."""
    if not isinstance(result, dict):
        return KeptResult(result, 0)
    succeeded = is_mcp and tool_result_succeeded(result, log=False)
    file = mcp_result_file(tool, call_id, result) if succeeded else None
    if file is not None:
        size = len(file.content) + len(json_bytes(_without(result, file.field)))
    else:
        whole = json_bytes(result)
        size = len(whole)
        if size <= threshold_bytes:
            return KeptResult(result, size)
        file = oversized_result_file(tool, call_id, result, size, whole=whole)
    if not await write(file):
        return None
    if size <= threshold_bytes:
        return KeptResult(saved_result(result, file), size)
    return KeptResult(sandbox_file_placeholder(result, file), size)


async def mcp_tool_config(
    agent: Any, tool: Optional[str], local_tools: Container[str]
) -> Optional[Dict[str, Any]]:
    """The tool's MCP registration, or None for a built-in tool."""
    if not isinstance(tool, str) or tool in local_tools:
        return None
    lookup = getattr(getattr(agent, "mcp_executor", None), "external_tool_config", None)
    if lookup is None:
        return None
    project_id = getattr(getattr(agent, "shared_context", None), "project_id", None)
    try:
        return await lookup(tool, project_id)
    except Exception as exc:
        logger.warning(
            "[TOOL_RESULT_FILE] project_id=%s tool=%s — registration lookup failed: %s; "
            "the call goes out as a built-in's would and its result is saved only "
            "if it is above the threshold",
            project_id, tool, exc,
        )
        return None


async def write_result_file(agent: Any, file: ResultFile) -> bool:
    project_id = getattr(getattr(agent, "shared_context", None), "project_id", None)
    manager = getattr(getattr(agent, "mcp_executor", None), "container_manager", None)
    agent_id = getattr(agent, "agent_id", None)
    if manager is None or not project_id:
        logger.warning(
            "[TOOL_RESULT_FILE] agent=%s path=%s — no project sandbox; result takes the archive path",
            agent_id, file.path,
        )
        return False
    try:
        written = await manager.write_file_in_container(
            project_id, file.path, file.content, sync_to_db=False
        )
    except Exception as exc:
        logger.warning(
            "[TOOL_RESULT_FILE] project_id=%s agent=%s path=%s — write failed: %s; result takes the archive path",
            project_id, agent_id, file.path, exc,
        )
        return False
    if isinstance(written, dict) and written.get("status") == "success":
        logger.info(
            "[TOOL_RESULT_FILE] project_id=%s agent=%s path=%s bytes=%d — saved",
            project_id, agent_id, file.path, len(file.content),
        )
        return True
    detail = (written.get("stderr") or written.get("error")) if isinstance(written, dict) else written
    logger.warning(
        "[TOOL_RESULT_FILE] project_id=%s agent=%s path=%s — write refused: %s; result takes the archive path",
        project_id, agent_id, file.path, detail,
    )
    return False


async def read_large_file(
    agent: Any, path: str, threshold_bytes: int, line_range: Optional[Tuple[int, int]]
) -> Optional[Dict[str, Any]]:
    """The start and end, or the asked lines, of a file above the threshold, cut
    in the sandbox so the backend never downloads it whole. None for a smaller
    file and for anything the normal read reports better: a missing file, a
    path outside the workdir, a sandbox that did not answer."""
    project_id = getattr(getattr(agent, "shared_context", None), "project_id", None)
    manager = getattr(getattr(agent, "mcp_executor", None), "container_manager", None)
    if manager is None or not project_id:
        return None
    try:
        target = workspace_path(path)
    except ValueError:
        return None
    try:
        ran = await manager.execute_in_container(
            project_id, _large_file_command(target, threshold_bytes, line_range)
        )
    except Exception as exc:
        logger.warning(
            "[TOOL_RESULT_FILE] project_id=%s path=%s — size probe failed: %s; reading it whole",
            project_id, path, exc,
        )
        return None
    lines = str(ran.get("stdout") or "").splitlines() if isinstance(ran, dict) else []
    if not isinstance(ran, dict) or ran.get("exit_code") != 0 or len(lines) < 2:
        return None
    try:
        size = int(lines[0])
        parts = [base64.b64decode(part) for part in lines[1:]]
    except ValueError:
        return None
    logger.info(
        "[TOOL_RESULT_FILE] project_id=%s path=%s bytes=%d — read in the sandbox, not downloaded",
        project_id, path, size,
    )
    if line_range is None:
        head, tail = (parts + [b""])[:2]
        return {
            "status": "success",
            "path": path,
            "size_bytes": size,
            "preview": joined_preview(head, tail, size, where=f"in {path}"),
            "note": (
                f"The file is {size} bytes, more than the {threshold_bytes} bytes read whole, "
                "so `preview` shows only its start and end. Read a line range with "
                "start_line and end_line, or work on it in bash (jq, head, sed -n, grep)."
            ),
        }
    chunk = parts[0]
    cap = _line_range_cap(threshold_bytes)
    out: Dict[str, Any] = {
        "status": "success",
        "path": path,
        "content": chunk[:cap].decode("utf-8", errors="replace"),
        "start_line": line_range[0],
        "end_line": line_range[1],
    }
    if len(chunk) > cap:
        out["truncated"] = True
        out["note"] = (
            f"These lines hold more than {cap} bytes; only the first {cap} are "
            "shown. Read fewer lines, or work on the file in bash."
        )
    return out


def _line_range_cap(threshold_bytes: int) -> int:
    # Half, so the lines stay under the threshold once JSON-escaped into the
    # result; at the full threshold every capped read would be saved again.
    return max(threshold_bytes // 2, 1)


def _large_file_command(path: str, threshold_bytes: int, line_range: Optional[Tuple[int, int]]) -> str:
    # Portable sh on purpose: wc -c and tail -c seek on a regular file instead of
    # reading it, and base64 keeps any bytes intact through the text stream.
    encoded = 'base64 | tr -d "\\n"; echo'
    if line_range is None:
        show = (
            f'head -c {_PREVIEW_HEAD_BYTES} < "$f" | {encoded}; '
            f'tail -c {_PREVIEW_TAIL_BYTES} < "$f" | {encoded}'
        )
    else:
        start, end = line_range
        show = (
            f'sed -n "{start},{end}p;{end}q" < "$f" '
            f"| head -c {_line_range_cap(threshold_bytes) + 1} | {encoded}"
        )
    return (
        f"f={shlex.quote(path)}; [ -f \"$f\" ] || exit {_NOT_A_FILE_EXIT}; "
        f"s=$(wc -c < \"$f\") || exit {_NOT_A_FILE_EXIT}; s=$((s)); echo \"$s\"; "
        f"[ \"$s\" -gt {threshold_bytes} ] || exit 0; {show}"
    )


def _without(result: Dict[str, Any], field: Optional[str]) -> Dict[str, Any]:
    return {key: value for key, value in result.items() if key != field}
