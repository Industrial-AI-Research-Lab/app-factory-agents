from __future__ import annotations

import json
import logging
import shlex
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from sandbox.session import SessionUnavailableError
from tools.attachment_tools import ATTACHMENT_FETCH_DIR
from tools.tenant_artifact_tools import TENANT_ARTIFACT_FETCH_DIR
from utils.project_paths import workspace_path

logger = logging.getLogger(__name__)

FILE_REFERENCE_KEY = "$file"
DOWNLOAD_ROOTS = (ATTACHMENT_FETCH_DIR, TENANT_ARTIFACT_FETCH_DIR)

_ALLOWED_PLACES = (
    "a file must be in the workdir or in a folder attachment_fetch or "
    "tenant_artifact_fetch downloads to"
)

FILE_REFERENCE_HINT = (
    "A tool result that names a file in saved_as or path has its content in that file "
    "under .AppFactory/tool_results/: a saved_as file holds the value of the result's data "
    "without the status wrapper (its text when there is no data), and a preview's note "
    "says what the file at its path holds. To pass JSON from a file to an MCP tool, write "
    '{"$file": "<path>"} where the value goes (a workdir path, or a file '
    "attachment_fetch downloaded): AppFactory sends the file's JSON in its place. "
    "Cut such files here with jq or python."
)


class FileReferenceError(Exception):
    def __init__(self, code: str, field: str, path: Optional[str] = None, detail: str = ""):
        self.code = code
        self.field = field
        self.path = path
        super().__init__(f"{code} at {field}" + (f": {detail}" if detail else ""))

    def as_result(self) -> Dict[str, Any]:
        return {
            "status": "error",
            "error_type": "file_reference",
            "code": self.code,
            "field": self.field,
            "path": self.path,
            "error": str(self),
        }


@dataclass(frozen=True)
class FileReference:
    field: str
    path: str
    # What the sandbox reads: workdir-relative, or absolute in a download folder.
    target: str = ""
    size_bytes: int = 0

    def as_file(self) -> Dict[str, Any]:
        return {"field": self.field, "path": self.path, "size_bytes": self.size_bytes}


def with_file_reference_hint(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The tool list with the hint added to bash, as copies: the schemas themselves
    are shared across agents. An agent without bash gets no result files, so its
    tools are left as they are."""
    hinted = []
    for tool in tools:
        function = tool.get("function") or {}
        if function.get("name") == "bash":
            description = f"{function.get('description') or ''} {FILE_REFERENCE_HINT}".strip()
            tool = {**tool, "function": {**function, "description": description}}
        hinted.append(tool)
    return hinted


def _references(value: Any, field: str = "$") -> Iterator[Tuple[str, Dict[str, Any]]]:
    if isinstance(value, str) and value.startswith("$file:"):
        raise FileReferenceError(
            "invalid_reference", field, value[6:],
            'write a file reference as {"$file": "<path>"} with no other keys',
        )
    if isinstance(value, dict):
        if FILE_REFERENCE_KEY in value:
            yield field, value
            return
        for key, item in value.items():
            yield from _references(item, f"{field}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _references(item, f"{field}[{index}]")


def file_references(args: Any, *, download_roots: Sequence[str] = DOWNLOAD_ROOTS) -> List[FileReference]:
    """Every ``{"$file": path}`` in the arguments, in order, with its paths
    checked as far as they can be without the sandbox."""
    found = []
    for field, reference in _references(args):
        path = reference[FILE_REFERENCE_KEY]
        if (
            set(reference) != {FILE_REFERENCE_KEY}
            or not isinstance(path, str)
            or not path.strip()
            or any(char in path for char in "\n\t\0")
        ):
            raise FileReferenceError(
                "invalid_reference",
                field,
                path if isinstance(path, str) else None,
                'write a file reference as {"$file": "<path>"} with no other keys',
            )
        found.append(FileReference(field, path, _target(field, path, download_roots)))
    return found


def _target(field: str, path: str, download_roots: Sequence[str]) -> str:
    try:
        target = workspace_path(path)
    except ValueError as exc:
        raise FileReferenceError("path_not_allowed", field, path, _ALLOWED_PLACES) from exc
    if target.startswith("/") and not any(_inside(target, root) for root in download_roots):
        raise FileReferenceError("path_not_allowed", field, path, _ALLOWED_PLACES)
    return target


def _inside(path: str, root: str) -> bool:
    return path.startswith(root.rstrip("/") + "/")


def _sandbox(agent: Any) -> Tuple[Any, Optional[str]]:
    project_id = getattr(getattr(agent, "shared_context", None), "project_id", None)
    manager = getattr(getattr(agent, "mcp_executor", None), "container_manager", None)
    return manager, project_id


async def locate_file_references(
    agent: Any, refs: Sequence[FileReference], *, download_roots: Sequence[str] = DOWNLOAD_ROOTS
) -> List[FileReference]:
    """The references with the size and real path of each file, found without
    downloading anything; a symlink out of the allowed places is refused here."""
    if not refs:
        return []
    manager, project_id = _sandbox(agent)
    if manager is None or not project_id:
        raise FileReferenceError("sandbox_unavailable", refs[0].field, refs[0].path, "the project has no sandbox")
    command = _probe_command([ref.target for ref in refs])
    try:
        ran = await manager.execute_in_container(project_id, command)
    except Exception as exc:
        raise FileReferenceError("sandbox_unavailable", refs[0].field, refs[0].path, str(exc)[:200]) from exc
    lines = str(ran.get("stdout") or "").splitlines() if isinstance(ran, dict) else []
    workdir = lines[0].split("\t")[1] if lines and lines[0].startswith("workdir\t") else None
    answers = [line.split("\t") for line in lines if line.split("\t")[0] in ("file", "other", "missing")]
    if workdir is None or len(answers) != len(refs):
        detail = (ran.get("stderr") if isinstance(ran, dict) else "") or "the sandbox did not answer"
        raise FileReferenceError("sandbox_unavailable", refs[0].field, refs[0].path, str(detail)[:200])
    located = []
    for ref, answer in zip(refs, answers):
        if answer[0] == "missing":
            raise FileReferenceError("file_not_found", ref.field, ref.path, f"{ref.path} does not exist in the sandbox")
        if answer[0] == "other":
            raise FileReferenceError("not_a_file", ref.field, ref.path, f"{ref.path} is not a regular file")
        size, real = int(answer[1]), answer[2]
        if _inside(real, workdir):
            target = real[len(workdir.rstrip("/")) + 1:]
        # The download folders' own paths, not their realpath: a folder replaced
        # by a symlink must not move the boundary to wherever it points.
        elif any(_inside(real, root) for root in download_roots):
            target = real
        else:
            raise FileReferenceError("path_not_allowed", ref.field, ref.path, f"it leads to {real}; {_ALLOWED_PLACES}")
        located.append(replace(ref, target=target, size_bytes=size))
    return located


def _probe_command(targets: Sequence[str]) -> str:
    # One round trip covers all references of the call.
    quoted_targets = " ".join(shlex.quote(target) for target in targets)
    return (
        "w=$(pwd -P) || exit 1; printf 'workdir\\t%s\\n' \"$w\"; "
        f"for p in {quoted_targets}; do "
        "if r=$(realpath -- \"$p\" 2>/dev/null) && [ -e \"$r\" ]; then "
        "if [ -f \"$r\" ]; then printf 'file\\t%s\\t%s\\n' \"$(wc -c < \"$r\" | tr -d ' ')\" \"$r\"; "
        "else printf 'other\\t0\\t%s\\n' \"$r\"; fi; "
        "else printf 'missing\\n'; fi; done"
    )


async def read_file_references(agent: Any, args: Any, refs: Sequence[FileReference]) -> Any:
    """The arguments with each reference replaced by its file's JSON; ``args``
    itself is left as the agent wrote it, for the journal and events."""
    if not refs:
        return args
    manager, project_id = _sandbox(agent)
    values = []
    for ref in refs:
        try:
            data = await manager.read_file_bytes_from_container(project_id, ref.target)
        except SessionUnavailableError as exc:
            raise FileReferenceError("sandbox_unavailable", ref.field, ref.path, str(exc)[:200]) from exc
        except Exception as exc:
            raise FileReferenceError("read_failed", ref.field, ref.path, str(exc)[:200]) from exc
        try:
            values.append(json.loads(data, parse_constant=_reject_constant))
        except ValueError as exc:
            raise FileReferenceError("not_json", ref.field, ref.path, str(exc)[:200]) from exc
    resolved = _substituted(args, iter(values))
    if not isinstance(resolved, dict):
        raise FileReferenceError("invalid_reference", "$", refs[0].path, "the arguments must stay an object")
    logger.info(
        "[FILE_REF] project_id=%s files=%s — references replaced",
        project_id, [(ref.field, ref.size_bytes) for ref in refs],
    )
    return resolved


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _substituted(value: Any, values: Iterator[Any]) -> Any:
    if isinstance(value, dict):
        if FILE_REFERENCE_KEY in value:
            return next(values)
        return {key: _substituted(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [_substituted(item, values) for item in value]
    return value
