from __future__ import annotations

import json
import logging
import posixpath
import re
import shlex
from fnmatch import fnmatch
from typing import Any, Dict, List, Optional, Set, Tuple

from llm.agent_model_params import DEFAULT_AGENT_MODEL
from tools.unified_diff import UnifiedDiffError, apply_unified_diff
from tools.call_scope import SCOPED_TOOLS, call_scope_args, scoped_run_id
from tools.web_search import web_search
from deploy.stack_detector import detect_stack
from deploy.repair import analyze_and_repair
from storage.artifact_store import ArtifactStore
from schemas import TaskSchema
from context.shared_context import FULL_CONTEXT_READS_TOKEN
from utils.phase_output_contract import PhaseOutputSchemaError, validate_phase_output
from utils.project_paths import (
    split_workspace_parent,
    strip_project_path_prefixes,
    workspace_path,
)
from tools.agent_allowed_tools import effective_allowed_tool_ids
from tools.external_mcp import tool_call_request_bytes
from tools.mcp_executor import fan_out_calls
from tools.mcp_request_cap import request_cap_bytes, request_too_large
from tools.mcp_tool_ids import mcp_rpc_tool_name
from .bash_cat_guard import is_cat_file_write
from .delegation import DelegationManager
from .file_references import (
    FileReferenceError,
    file_references,
    locate_file_references,
    read_file_references,
)
from .sandbox_tool_results import (
    keep_in_sandbox,
    mcp_tool_config,
    read_large_file,
    write_result_file,
)
from .tool_result_files import in_tool_results
from .tool_repetition import RepeatedCall, ToolRepetitionTracker

logger = logging.getLogger(__name__)

# Bounds how long one search can take — the sandbox costs a round trip per
# directory listed and per file read — not what a search is allowed to look at.
_MAX_WALK_FILES = 5000

# create_file, edit_file and find_replace_in_file are listed too: an agent
# granted them calls them by name, bypassing create and edit.
_CREATOR_TOOL_NAMES = {
    "create", "edit", "todo_write", "create_file", "edit_file", "find_replace_in_file",
}


class SearchPathError(ValueError):
    """The search root could not be read at all, as opposed to being empty."""

    def __init__(
        self,
        message: str,
        *,
        error_type: Optional[str] = None,
        outcome_unknown: Any = None,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.outcome_unknown = outcome_unknown


def _search_path_error_from_tool(res: Dict[str, Any], fallback: str) -> SearchPathError:
    return SearchPathError(
        str(res.get("error") or fallback),
        error_type=res.get("error_type"),
        outcome_unknown=res.get("outcome_unknown"),
    )


def _search_tool_error(exc: SearchPathError, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"status": "error", "error": str(exc), "matches": [], **extra}
    if exc.error_type:
        out["error_type"] = exc.error_type
    if exc.outcome_unknown:
        out["outcome_unknown"] = exc.outcome_unknown
    return out


def _search_found(
    matches: List[Any], skipped: List[Dict[str, str]], **extra: Any
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"status": "success", **extra, "matches": matches}
    if skipped:
        out["skipped"] = skipped
    return out


# The tool always took Python `re` patterns; PCRE (-P) is the grep dialect closest to them.
_GREP_FLAGS = ("-rnH", "-P", "--null", "--color=never")
# Below run_command's 120 s transport timeout, so a slow search still ends with grep's answer;
# the listing after grep gets what is left of the longer limit.
_GREP_SECONDS = 100
_GREP_COMMAND_SECONDS = 110
# One matching line of minified JSON can be megabytes, and grep prints the whole line;
# together the two caps bound what one search pulls out of the sandbox.
_GREP_LINE_BYTES = 4000
_GREP_MAX_RESULTS = 1000
# `.AppFactory` is AppFactory's own folder: saved tool results, todos, memory.
_GREP_SKIPPED_DIRS = (".git", "node_modules", "__pycache__", ".AppFactory")
_GREP_EXIT_MARKER = "__AppFactory_grep_exit="
# Printed with a NUL after it: no file name holds one, so grep's complaints before it cannot forge it.
_GREP_LISTING_MARKER = "__AppFactory_grep_not_utf8"
_GREP_LISTING_EXIT = "__AppFactory_grep_not_utf8_exit="
_GREP_NOT_ALL_SEARCHED = (
    "not every file was searched for lines that match only across bytes that are not UTF-8, "
    "so such lines may be missing"
)
_GREP_BINARY = "binary file matches"
# 1: no line matched; 141: head had its lines and closed the pipe on grep.
_GREP_ANSWERED = frozenset({0, 1, 141})
_GREP_STOP = re.compile(
    r"(?:(?P<path>.*): )?(?P<reason>exceeded PCRE's .* limit|exhausted PCRE JIT stack"
    r"|PCRE detected recurse loop|internal PCRE error: -?\d+|memory exhausted)"
)


def _grep_argv(*, case_sensitive: bool, max_results: Optional[int] = None) -> List[str]:
    argv = ["grep", *_GREP_FLAGS]
    if max_results is not None:
        argv.append(f"--max-count={max_results}")
    if not case_sensitive:
        argv.append("-i")
    return argv


def _grep_pipeline(command: str, lines: int, listing: str = "") -> str:
    # head and cut end the pipeline, so its status is theirs: grep's own goes to stderr.
    # -i folds Cyrillic only under a UTF-8 locale.
    group = f'LC_ALL=C.UTF-8 timeout {_GREP_SECONDS} {command}; s=$?; echo "{_GREP_EXIT_MARKER}$s" >&2;'
    if listing:
        # Only stderr is safe after grep: head may have closed stdout, and a write there ends the group.
        # GNU timeout reads a limit of 0 as no limit.
        group = (
            f"t=$(date +%s); {group} case $s in 124|141) ;; *) printf '{_GREP_LISTING_MARKER}\\0' >&2; "
            f"s=124; left=$((t + {_GREP_COMMAND_SECONDS} - $(date +%s))); "
            f'[ "$left" -gt 0 ] && {{ LC_ALL=C.UTF-8 timeout "$left" {listing} >&2 2>/dev/null; s=$?; }}; '
            f'echo "{_GREP_LISTING_EXIT}$s" >&2;; esac;'
        )
    return f"{{ {group} }} | head -n {lines} | cut -b 1-{_GREP_LINE_BYTES}"


def _grep_command(query: str, root: str, *, case_sensitive: bool, max_results: int) -> str:
    # --exclude-dir also skips a root of that name, so a search rooted inside such a folder keeps it.
    inside = set(posixpath.normpath(root).split("/"))
    excluded = [f"--exclude-dir={name}" for name in _GREP_SKIPPED_DIRS if name not in inside]
    search = [*_grep_argv(case_sensitive=case_sensitive, max_results=max_results), *excluded, "-e", query, "--", root]
    # Under a UTF-8 locale grep ends a match at each byte that is not UTF-8, so `.*` never crosses
    # cp1251 text; -xv '.*' lists the files with such a line, and -I leaves out a file once it reads
    # a NUL byte there before such a line.
    listing = ["grep", "-rlsIxv", "--null", *excluded, "-e", ".*", "--", root]
    return _grep_pipeline(shlex.join(search), max_results, listing=shlex.join(listing))


def _grep_again_command(
    query: str, binary: List[str], listed: List[str], *, case_sensitive: bool, max_results: int
) -> str:
    utf8 = shlex.join([*_grep_argv(case_sensitive=case_sensitive, max_results=max_results), "-a", "-e", query])
    raw = shlex.join([*_grep_argv(case_sensitive=case_sensitive), "-a", "-e", query])
    # In the C locale a byte is one character, as each such byte is one U+FFFD to the agent. The
    # filter keeps only lines that are not UTF-8, which the UTF-8 search cannot match across, and
    # the per-file cap counts only those.
    not_utf8 = shlex.join(["grep", "-a", "-v", "-x", f"--max-count={max_results}", "-e", ".*"])
    has_nul = 'LC_ALL=C grep -qsa -P "\\x00" -- "$f"'
    script = (
        'n=$1; shift; for f in "$@"; do if [ "$n" -gt 0 ]; then n=$((n - 1)); '
        f'if {has_nul}; then printf "grep: %s: {_GREP_BINARY}\\n" "$f" >&2; else {utf8} -- "$f"; fi; '
        f'elif ! {has_nul}; then LC_ALL=C {raw} -- "$f" | {not_utf8}; fi; done'
    )
    # The count comes first, so no file name can be read as the line between the two kinds.
    files = shlex.join([str(len(binary)), *binary, *listed])
    # A file on both lists prints twice each line both searches match; twice the lines still hold
    # enough new ones to fill the answer.
    lines = max_results * 2 if set(binary) & set(listed) else max_results
    return _grep_pipeline(f"sh -c {shlex.quote(script)} sh {files}", lines)


def _grep_error(query: str, message: str, **extra: Any) -> Dict[str, Any]:
    return {"status": "error", "error": message, "query": query, "matches": [], **extra}


def _grep_path(path: str, root: str) -> str:
    # grep names what it finds under `.` as `./x`; any other root keeps the form it was given in.
    return path[2:] if root == "." and path.startswith("./") else path


def _grep_listing(res: Dict[str, Any], root: str) -> Tuple[Dict[str, Any], List[str], bool]:
    """Splits the listing of files that are not UTF-8 off the first command's answer: returns the
    answer without it, the listed paths, and whether the listing went through the whole tree."""
    head, marker, listing = str(res.get("stderr") or "").partition(f"{_GREP_LISTING_MARKER}\0")
    if not marker:
        return res, [], True
    names, end, status = listing.rpartition(_GREP_LISTING_EXIT)
    if not end:
        names, status = listing, ""
    # Each name ends with a NUL, so a name the listing was stopped inside of is left out. Status 2
    # also means a file it could not read, which the search before it names.
    paths = [_grep_path(name, root) for name in names.split("\0")[:-1]]
    return {**res, "stderr": head}, paths, status.strip() in ("0", "1", "2")


def _grep_result(res: Dict[str, Any], root: str, query: str) -> Dict[str, Any]:
    status: Optional[int] = None
    complaints: List[str] = []
    for line in str(res.get("stderr") or "").split("\n"):
        if line.startswith(_GREP_EXIT_MARKER):
            code = line[len(_GREP_EXIT_MARKER):].strip()
            status = int(code) if code.isdigit() else None
        elif line.strip():
            complaints.append(line[len("grep: "):] if line.startswith("grep: ") else line)

    infra = {key: res[key] for key in ("error_type", "outcome_unknown") if res.get(key)}
    if status is None:
        # The command never printed grep's status: the sandbox failed it or never ran it.
        message = str(res.get("error") or res.get("stderr") or "grep did not run in the sandbox")
        return _grep_error(query, message, **infra)
    if status == 124:
        # A timeout is grep's whole answer, so a stream lost after its status line changes nothing.
        return _grep_error(query, f"grep timed out after {_GREP_SECONDS} s; search a narrower path")
    if infra:
        # grep's status line goes straight to stderr while its matches wait in head's and cut's
        # buffers, so the stream can break after that line and before the matches.
        return _grep_error(query, "; ".join(complaints) or "the sandbox lost the rest of grep's answer", **infra)

    matches: List[Dict[str, Any]] = []
    for line in str(res.get("stdout") or "").split("\n"):
        path, nul, rest = line.partition("\0")
        number, colon, text = rest.partition(":")
        if nul and colon and number.isdigit():
            matches.append({"path": _grep_path(path, root), "line": int(number), "text": text.rstrip("\r")})
    # grep exits 2 both for files it could not read, which it skips and searches on
    # (`skipped` entries beside matches elsewhere, the answer without any), and for a
    # line it gives up on, which ends the whole search there.
    for complaint in complaints:
        stop = _GREP_STOP.fullmatch(complaint)
        if stop:
            where = f" at {_grep_path(stop['path'], root)}" if stop["path"] else ""
            message = f"grep stopped{where}: {stop['reason']}; files after it were not searched — simplify the pattern"
            return _grep_error(query, message)
    if status not in _GREP_ANSWERED and not (status == 2 and matches):
        return _grep_error(query, "; ".join(complaints) or f"grep exited with status {status}")

    skipped: List[Dict[str, str]] = []
    for complaint in complaints:
        path, sep, reason = complaint.rpartition(": ")
        skipped.append({"path": _grep_path(path, root), "error": reason} if sep else {"path": "", "error": complaint})
    return _search_found(matches, skipped, query=query)


def _request_bytes(config: Dict[str, Any], name: Any, args: Any) -> Optional[int]:
    """Size of the request the MCP client would send; None for arguments it
    could not send either (NaN), which then fail as they always have."""
    try:
        rpc_name = mcp_rpc_tool_name(config)
    except Exception:
        rpc_name = str(name)
    try:
        return tool_call_request_bytes(rpc_name, args)
    except (TypeError, ValueError):
        return None


def _saved_results_refusal(root: str, **extra: Any) -> Dict[str, Any]:
    return {
        "status": "error",
        "error": (
            f"{root} holds saved tool results, which the grep and glob tools skip; "
            "search them with grep or jq in bash, which reads them inside the sandbox"
        ),
        "matches": [],
        **extra,
    }


def _forward_refusal(res: Any, path: str) -> Optional[Dict[str, Any]]:
    """Forward an executor error (tenant deny, container down) instead of letting
    a handler rebuild it as success-with-empty-content — an agent that sees ""
    where the refusal was retries blind (three live dev runs, 2026-08-03)."""
    if isinstance(res, dict) and res.get("status") == "error":
        out: Dict[str, Any] = {
            "status": "error",
            "path": path,
            "error": str(res.get("error") or "tool execution failed"),
        }
        if res.get("error_type"):
            out["error_type"] = res["error_type"]
        if res.get("outcome_unknown"):
            out["outcome_unknown"] = res["outcome_unknown"]
        return out
    return None


class AgentToolDispatcher:
    def __init__(self, agent: Any, round_model: Optional[str] = None):
        self.agent = agent
        self.round_model = round_model
        self.tool_schemas: Optional[List[Dict]] = None
        self._read_paths: Set[str] = set()
        self._todo_path = ".AppFactory/todos.json"
        self._archive_store = None  # built on first use; moves oversized tool results to object storage
        # Set by generic_agent to splice the archive retrieval tools into the
        # live runner's schema list the moment a spill mints the run's first ref.
        self.on_archive_ref = None
        # True when the runner journals every result. A tenant's results are kept
        # in the sandbox only then: a revert finds the saved files in the journal.
        self.results_journaled = False
        self._repetition = ToolRepetitionTracker()

        # Dict-based dispatch map — extensible without if/elif chain
        self._dispatch_map: Dict[str, Any] = {
            "create": self._create,
            "read": self._read,
            "grep": self._grep,
            "glob": self._glob,
            "edit": self._edit,
            "bash": self._bash,
            "web_search": self._web_search,
            "todo_read": lambda args: self._todo_read(),
            "todo_write": self._todo_write,
            "task": self._task,
            "delegate_to_agent": self._delegate_to_agent,
            "context_read": self._context_read,
            "context_write": self._context_write,
            "deploy_from_artifacts": self._deploy_from_artifacts,
            "detect_stack": self._detect_stack,
            "analyze_and_repair": self._analyze_and_repair,
            "mcp_build_from_sandbox": self._mcp_build_from_sandbox,
            "mcp_probe_built_image": self._mcp_probe_built_image,
            "generate_image": self._generate_image,
        }

    def register_handler(self, tool_name: str, handler):
        """Register a custom dispatch handler for a tool name."""
        self._dispatch_map[tool_name] = handler

    @property
    def archive_store(self):
        """Built on first use. Reads S3 settings from the environment; gets the
        database handle (for saving the small locator record) from the agent's
        long-lived executor."""
        if self._archive_store is None:
            from storage.archive_store import ArchiveStore
            db = getattr(getattr(self.agent, "mcp_executor", None), "storage", None)
            self._archive_store = ArchiveStore.from_env(db)
        return self._archive_store

    async def handle(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        call = self._repetition.begin(payload.get("tool"), payload.get("args") or {})
        try:
            result = await self._handle_call(payload, call)
        except Exception:
            call.record({"status": "error"})
            raise
        if not call.recorded:
            call.record(result)
        if call.number >= 3:
            logger.warning(
                "[TOOL_REPEAT] agent=%s tool=%s consecutive_call=%s",
                getattr(self.agent, "agent_id", None), payload.get("tool"), call.number,
            )
        return call.annotate(result)

    async def _handle_call(self, payload: Dict[str, Any], call: RepeatedCall) -> Dict[str, Any]:
        """Dispatch a tool call, then move the result into object storage if it
        is too big to inline.

        The guard sits HERE, at the LLM-facing tool boundary — not down inside
        mcp_executor.execute_tool. `_read`/`_edit`/`_grep` read a file's full
        content via execute_tool and post-process it (truncate, apply a diff)
        before returning; a guard underneath them would hand `_edit` an empty
        placeholder and write it back, wiping the file. By the time control
        returns here the result is final, and a large result from an external
        tool reaches it through the fall-through in `_handle_inner`, so both the
        container and external paths are covered.
        """
        name = payload.get("tool")
        if self.tool_schemas is not None:
            allowed = {
                schema.get("function", {}).get("name")
                for schema in self.tool_schemas
                if isinstance(schema, dict)
            }
        else:
            from tools.agent_allowed_tools import effective_allowed_tool_ids

            allowed = getattr(self.agent, "_effective_allowed_tools", None)
            if allowed is None:
                allowed = effective_allowed_tool_ids(getattr(self.agent, "config", {}))
        if not isinstance(name, str) or name not in allowed:
            logger.warning(
                "[ALLOWLIST] agent=%s tool=%s — tool call refused",
                getattr(self.agent, "agent_id", None), name,
            )
            return {
                "status": "error",
                "error": {"code": "TOOL_NOT_ALLOWED", "message": "Tool is not allowed for this agent call"},
            }
        mcp_config = await mcp_tool_config(self.agent, name, self._dispatch_map)
        files: List[Dict[str, Any]] = []
        if mcp_config is not None:
            payload, files, refusal = await self._prepare_mcp_call(payload, mcp_config)
            if refusal is not None:
                return refusal
        exact_runtime = getattr(self.agent, "_exact_tool_runtime", None)
        result = (
            await exact_runtime.execute(payload)
            if exact_runtime is not None
            else await self._handle_inner(payload)
        )
        if mcp_config is not None and isinstance(result, dict) and result.get("error_type") == "request_too_large":
            result = self._request_refusal(
                name, mcp_config, result.get("request_bytes"), result.get("limit_bytes"), files
            )
        tool_id = payload.get("tool") if isinstance(payload, dict) else None
        call.record(result)
        sc = getattr(self.agent, "shared_context", None)
        tenant_id = self._tenant_id()
        # Vision bytes must reach the VL follow-up. Spill a journal-safe copy so
        # archive never stores data URLs; always return the live result when
        # image_data_url is present (scrubbed spill would drop the follow-up).
        from agents.vision_tool_result import has_live_vision_bytes, journal_safe_tool_result

        live_vision = has_live_vision_bytes(result)
        spill_input = journal_safe_tool_result(result) if live_vision else result
        from storage.archive_store import (
            take_deferred_data_copy_job,
            take_last_spill_measure_bytes,
        )
        from utils.heap_reclaim import schedule_heap_reclaim_if_large

        call_id = payload.get("tool_call_id") if isinstance(payload, dict) else None
        kept_bytes = None
        try:
            if self.results_journaled and not live_vision and self._can_work_on_big_files():
                kept = await keep_in_sandbox(
                    result,
                    tool=tool_id,
                    call_id=call_id,
                    is_mcp=mcp_config is not None,
                    threshold_bytes=await self.archive_store.resolve_threshold_bytes(tenant_id),
                    write=lambda file: write_result_file(self.agent, file),
                )
                if kept is not None:
                    kept_bytes = kept.measured_bytes
                    return kept.result
            spilled = await self.archive_store.maybe_spill(
                spill_input,
                project_id=getattr(sc, "project_id", None),
                tool_id=tool_id,
                run_id=getattr(sc, "run_id", None),
                agent_id=getattr(self.agent, "agent_id", None),
                tenant_id=tenant_id,
                tool_call_id=call_id,
                # Deferred so archive.created reaches the UI before the clean copy's
                # synchronous serialization blocks the loop; the agent waits for it either way.
                defer_data_copy=True,
            )
            if isinstance(spilled, dict) and spilled.get("kind") == "archive_ref":
                await self._after_archive_spill(spilled)
            return result if live_vision else spilled
        finally:
            # Cancel during archive.created (or recovery wiring) must still
            # create_task the clean copy — the ContextVar is otherwise dropped
            # with the cancelled tool task while the raw spill already exists.
            data_copy_job = take_deferred_data_copy_job()
            size = take_last_spill_measure_bytes() or kept_bytes
            after = None
            if data_copy_job is not None:
                after = self.archive_store.schedule_clean_data_copy_job(data_copy_job)
            # Clean copy keeps result["data"] alive; trim after that task, else next turn.
            schedule_heap_reclaim_if_large(size, after=after)

    def _tenant_id(self) -> str:
        # Canonical tenant so later retrieval can scope archives per tenant.
        # Absent tenant → root (an archive key needs a concrete scope; base.py's
        # tool-search instead passes None through). "__default__" → "__root__"
        # per the migrate_default_tenant_to_root rename.
        tenant_id = getattr(getattr(self.agent, "shared_context", None), "tenant_id", None)
        tenant_id = tenant_id or "__root__"
        return "__root__" if tenant_id == "__default__" else tenant_id

    async def _prepare_mcp_call(
        self, payload: Dict[str, Any], config: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """The payload to send with each ``$file`` replaced by its JSON, the files
        it carries, and a refusal the agent gets instead when it must not go out."""
        name = payload.get("tool")
        args = payload.get("args") or {}
        cap = request_cap_bytes((config.get("metadata") or {}).get("external_mcp"))
        try:
            refs = await locate_file_references(self.agent, file_references(args))
            files = [ref.as_file() for ref in refs]
            if cap is not None and any(ref.size_bytes > cap for ref in refs):
                return payload, files, self._request_refusal(name, config, None, cap, files)
            resolved = await read_file_references(self.agent, args, refs)
        except FileReferenceError as exc:
            logger.warning(
                "[FILE_REF] agent=%s tool=%s — refused before the call: %s",
                getattr(self.agent, "agent_id", None), name, exc,
            )
            return payload, [], exc.as_result()
        if cap is not None:
            size = _request_bytes(config, name, resolved)
            if size is not None and size > cap:
                return payload, files, self._request_refusal(name, config, size, cap, files)
        if resolved is args:
            return payload, files, None
        return {**payload, "args": resolved, "public_args": args}, files, None

    def _request_refusal(
        self,
        name: Any,
        config: Dict[str, Any],
        request_bytes: Optional[int],
        limit_bytes: Optional[int],
        files: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        refusal = request_too_large(tool=name, request_bytes=request_bytes, limit_bytes=limit_bytes, files=files)
        logger.warning(
            "[MCP_REQUEST_CAP] tool=%s server=%s agent=%s project_id=%s request_bytes=%s "
            "limit_bytes=%s source=%s files=%s",
            name,
            config.get("mcp_server"),
            getattr(self.agent, "agent_id", None),
            getattr(getattr(self.agent, "shared_context", None), "project_id", None),
            request_bytes,
            limit_bytes,
            refusal["limit_source"],
            [(f["path"], f["size_bytes"]) for f in files],
        )
        return refusal

    def _can_work_on_big_files(self) -> bool:
        # Bash, not read: read gives only the start of a line over half the threshold,
        # and a JSON result is saved as one line. An agent without bash reads files
        # whole instead; big results go to the archive, whose tools search them whole.
        allowed = getattr(self.agent, "_effective_allowed_tools", None)
        if allowed is None:
            allowed = effective_allowed_tool_ids(getattr(self.agent, "config", {}))
        return "bash" in allowed

    async def _after_archive_spill(self, placeholder: Dict[str, Any]) -> None:
        """archive.created + the conditional-attach hook. Best-effort by design:
        the blob and ref are already safe — a UI event or schema splice failing
        must not turn a successful tool call into an error."""
        await self._emit_archive_created(placeholder)
        hook = self.on_archive_ref
        if callable(hook):
            try:
                hook()
            except Exception as exc:
                logger.warning("[ARCHIVE] on_archive_ref hook failed: %s", exc)

    async def _emit_archive_created(self, placeholder: Dict[str, Any]) -> None:
        sc = getattr(self.agent, "shared_context", None)
        project_id = getattr(sc, "project_id", None)
        emitter = getattr(self.agent, "event_emitter", None)
        if emitter is not None and project_id:
            try:
                await emitter.emit(
                    "archive.created",
                    getattr(sc, "run_id", None),
                    {
                        "project_id": project_id,
                        "ref_id": placeholder.get("ref_id"),
                        "size_bytes": placeholder.get("size_bytes"),
                        "content_type": placeholder.get("content_type"),
                        "agent_id": getattr(self.agent, "agent_id", None),
                    },
                )
            except Exception as exc:
                logger.warning(
                    "[ARCHIVE] archive.created emit failed for %s: %s",
                    placeholder.get("ref_id"), exc,
                )

    async def _handle_inner(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        name = payload.get("tool")
        args = payload.get("args") or {}
        if name in _CREATOR_TOOL_NAMES:
            # Underscore-prefixed args are stripped from tool events and OTel
            # spans, so the creator stays out of traces. run_id stamps
            # file_artifacts on create/edit so scoped revert can find them.
            args = {
                **args,
                "_creator": {
                    "kind": "agent",
                    "agent_id": getattr(self.agent, "agent_id", None),
                    "tool": name,
                },
                "_run_id": scoped_run_id(
                    getattr(self.agent, "shared_context", None)
                ),
            }
        if name in SCOPED_TOOLS:
            args = {**args, **call_scope_args(self.agent, payload.get("tool_call_id"))}
        if hasattr(self.agent, "ensure_not_cancelled"):
            self.agent.ensure_not_cancelled(f"tool_dispatch:{name or 'unknown'}")

        handler = self._dispatch_map.get(name)
        if handler:
            if name in ("deploy_from_artifacts", "detect_stack", "analyze_and_repair"):
                logger.info(f"[DEPLOY] [DISPATCH] tool call: {name}, args_keys={list(args.keys()) if args else []}")
            return await handler(args)

        # Fallback: route to agent.execute_tool which reaches MCPToolExecutor.
        # This covers external MCP tools (source=mcp_server) whose names are not
        # in _dispatch_map but whose schemas were exposed to the LLM via tool_registry.
        logger.info(f"[DISPATCH] No local handler for '{name}', routing to agent.execute_tool")
        public_args = payload.get("public_args")
        try:
            if public_args is not None:
                return await self.agent.execute_tool(name, args, public_params=public_args)
            result = await self.agent.execute_tool(name, args)
            return result
        except Exception as exc:
            logger.error(f"[DISPATCH] agent.execute_tool('{name}') failed: {exc}")
            return {"status": "error", "error": str(exc)}

    async def _read(self, args: Dict[str, Any]) -> Dict[str, Any]:
        attachment_id = str(args.get("attachment_id") or "").strip()
        path = str(args.get("path") or "").strip()

        if attachment_id and not path:
            fetch = await self.agent.execute_tool("attachment_fetch", {"attachment_id": attachment_id})
            refusal = _forward_refusal(fetch, attachment_id)
            if refusal:
                refusal["attachment_id"] = attachment_id
                return refusal
            if not isinstance(fetch, dict) or fetch.get("status") != "success":
                err = fetch.get("error") if isinstance(fetch, dict) else "attachment_fetch failed"
                return {"status": "error", "attachment_id": attachment_id, "error": str(err)}
            path = str(fetch.get("path") or "")

        if not path:
            return {"status": "error", "error": "Missing path or attachment_id"}

        start_line = args.get("start_line")
        end_line = args.get("end_line")
        line_range = (
            (start_line, end_line)
            if isinstance(start_line, int) and isinstance(end_line, int)
            and start_line >= 1 and end_line >= start_line
            else None
        )
        if self._can_work_on_big_files():
            threshold = await self.archive_store.resolve_threshold_bytes(self._tenant_id())
            large = await read_large_file(self.agent, path, threshold, line_range)
            if large is not None:
                self._read_paths.add(path)
                if attachment_id:
                    large["attachment_id"] = attachment_id
                return large

        res = await self.agent.execute_tool("read_file", {"path": path})
        refusal = _forward_refusal(res, path)
        if refusal:
            if attachment_id:
                refusal["attachment_id"] = attachment_id
            return refusal
        if not isinstance(res, dict):
            out = {"status": "error", "path": path, "error": "read_file returned no result"}
            if attachment_id:
                out["attachment_id"] = attachment_id
            return out
        content = res.get("content", "")

        if line_range is not None:
            lines = content.splitlines(keepends=False)
            sliced = lines[start_line - 1 : end_line]
            content = "\n".join(sliced) + ("\n" if content.endswith("\n") else "")

        truncated = False
        total_lines = None
        if not (isinstance(start_line, int) and isinstance(end_line, int)):
            max_lines = int(args.get("max_lines") or 800)
            if max_lines > 0:
                lines = content.splitlines(keepends=False)
                total_lines = len(lines)
                if total_lines > max_lines:
                    content = "\n".join(lines[:max_lines])
                    if content and content[-1] != "\n" and res.get("content", "").endswith("\n"):
                        content += "\n"
                    truncated = True
                    start_line = 1
                    end_line = max_lines

        self._read_paths.add(path)
        payload = {"status": "success", "path": path, "content": content}
        if attachment_id:
            payload["attachment_id"] = attachment_id
        if truncated:
            payload.update({
                "truncated": True,
                "total_lines": total_lines,
                "start_line": start_line,
                "end_line": end_line,
            })
        return payload

    async def _bash(self, args: Dict[str, Any]) -> Dict[str, Any]:
        command = str(args.get("command") or "")
        if not command.strip():
            return {"status": "error", "error": "Missing command"}

        if is_cat_file_write(command):
            return {"status": "error", "error": "Use create/edit tools for file writes; avoid cat-based writes in bash"}

        params: Dict[str, Any] = {"command": command}
        if args.get("cwd"):
            params["cwd"] = str(args.get("cwd"))
        return await self.agent.execute_tool("run_command", params)

    async def _create(self, args: Dict[str, Any]) -> Dict[str, Any]:
        path = str(args.get("path") or "").strip()
        content = args.get("content")
        if not path or not isinstance(content, str):
            return {"status": "error", "error": "Missing path or content"}
        exists, refusal = await self._file_exists_or_refusal(path)
        if refusal:
            return refusal
        if exists:
            return {"status": "error", "error": "File already exists; read then edit instead of create"}
        res = await self.agent.execute_tool(
            "create_file",
            {
                "path": path,
                "content": content,
                "_creator": args.get("_creator"),
                "_run_id": args.get("_run_id"),
            },
        )
        refusal = _forward_refusal(res, path)
        if refusal:
            return refusal
        self._read_paths.add(path)
        return {"status": "success", "path": path}

    async def _web_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or "").strip()
        max_results = args.get("max_results")
        if isinstance(max_results, int):
            return await web_search(query=query, max_results=max_results)
        return await web_search(query=query)

    async def _glob(self, args: Dict[str, Any]) -> Dict[str, Any]:
        pattern = str(args.get("pattern") or "").strip()
        root = str(args.get("path") or ".").strip() or "."
        max_results = int(args.get("max_results") or 50)
        if not pattern:
            return {"status": "error", "error": "Missing pattern", "matches": []}
        if in_tool_results(root):
            return _saved_results_refusal(root)

        skipped: List[Dict[str, str]] = []
        try:
            paths = await self._walk_files(root, unreadable_folders=skipped)
        except SearchPathError as e:
            return _search_tool_error(e)

        matches: List[str] = []
        for p in paths:
            if fnmatch(p, pattern) or fnmatch(strip_project_path_prefixes(p), pattern):
                matches.append(p)
                if len(matches) >= max_results:
                    break
        return _search_found(matches, skipped, pattern=pattern)

    async def _grep(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or "").strip()
        root = str(args.get("path") or ".").strip() or "."
        case_sensitive = bool(args.get("case_sensitive") or False)
        max_results = max(1, min(int(args.get("max_results") or 50), _GREP_MAX_RESULTS))
        if not query:
            return {"status": "error", "error": "Missing query", "matches": []}
        if in_tool_results(root):
            return _saved_results_refusal(root, query=query)

        # grep -P would refuse a broken pattern too; this keeps the error the tool always
        # gave, without a round trip to the sandbox.
        try:
            re.compile(query)
        except Exception as e:
            return {"status": "error", "error": f"Invalid regex: {e}", "matches": []}

        command = _grep_command(query, root, case_sensitive=case_sensitive, max_results=max_results)
        res = await self.agent.execute_tool("run_command", {"command": command})
        res, listed, listed_all = _grep_listing(res if isinstance(res, dict) else {}, root)
        found = _grep_result(res, root, query)
        return await self._grep_again(
            found, listed, listed_all, query, root, case_sensitive=case_sensitive, max_results=max_results
        )

    async def _grep_again(
        self,
        found: Dict[str, Any],
        listed: List[str],
        listed_all: bool,
        query: str,
        root: str,
        *,
        case_sensitive: bool,
        max_results: int,
    ) -> Dict[str, Any]:
        # Under a UTF-8 locale grep prints no matching line with bytes that are not UTF-8 (a cp1251
        # CSV) and calls the file binary, as it does a file with NUL bytes. Only files without a
        # NUL byte are searched again with -a, so real binary files still print nothing.
        if found["status"] != "success":
            return found
        room = max(max_results - len(found["matches"]), 0)
        skipped = found.get("skipped", [])
        # execd sends U+FFFD in place of name bytes that are not UTF-8, so such a path opens nothing.
        binary = [
            entry["path"] for entry in skipped
            if entry["error"] == _GREP_BINARY and entry["path"] and "\ufffd" not in entry["path"]
        ][:room]
        not_utf8 = [path for path in listed if "\ufffd" not in path][: room - len(binary)]
        note = {"path": root, "error": _GREP_NOT_ALL_SEARCHED}
        if not listed_all or (room and len(not_utf8) < len(listed)):
            skipped = [*skipped, note]
            found = _search_found(found["matches"], skipped, query=query)
        if not binary and not not_utf8:
            return found
        # Same caps as the first search, because -a prints again the lines it returned from these files.
        command = _grep_again_command(
            query, binary, not_utf8, case_sensitive=case_sensitive, max_results=max_results
        )
        res = await self.agent.execute_tool("run_command", {"command": command})
        again = _grep_result(res if isinstance(res, dict) else {}, root, query)
        if again["status"] != "success":
            # The first answer names no listed file, so only the note says their lines are missing.
            if not_utf8 and note not in skipped:
                found = _search_found(found["matches"], [*skipped, note], query=query)
            return found
        matches = list(found["matches"])
        seen = {(match["path"], match["line"]) for match in matches}
        for match in again["matches"]:
            if (match["path"], match["line"]) not in seen:
                seen.add((match["path"], match["line"]))
                matches.append(match)
        # A file searched after head already had its lines prints nothing, so it keeps its note.
        answered = {m["path"] for m in again["matches"]} | {e["path"] for e in again.get("skipped", [])}
        kept = [entry for entry in skipped if not (entry["error"] == _GREP_BINARY and entry["path"] in answered)]
        return _search_found(matches[:max_results], kept + again.get("skipped", []), query=query)

    async def _edit(self, args: Dict[str, Any]) -> Dict[str, Any]:
        path = str(args.get("path") or "").strip()
        diff_text = str(args.get("diff") or "")
        if not path or not diff_text:
            return {"status": "error", "error": "Missing path or diff"}

        exists, refusal = await self._file_exists_or_refusal(path)
        if refusal:
            return refusal
        if exists and path not in self._read_paths:
            return {"status": "error", "error": "Read before Edit: file has not been read"}

        original = ""
        if exists:
            rf = await self.agent.execute_tool("read_file", {"path": path})
            # A failed re-read must stop the edit: applying the diff against ""
            # writes the hunk alone back — truncating the file to that hunk.
            refusal = _forward_refusal(rf, path)
            if refusal is None and not isinstance(rf, dict):
                refusal = {"status": "error", "path": path, "error": "read_file returned no result"}
            if refusal:
                return refusal
            original = rf.get("content", "")

        try:
            updated = apply_unified_diff(original, diff_text)
        except UnifiedDiffError as e:
            return {"status": "error", "error": str(e)}

        res = await self.agent.execute_tool(
            "edit_file",
            {
                "path": path,
                "content": updated,
                "_creator": args.get("_creator"),
                "_run_id": args.get("_run_id"),
            },
        )
        refusal = _forward_refusal(res, path)
        if refusal:
            return refusal
        self._read_paths.add(path)
        return {"status": "success", "path": path}

    async def _todo_read(self) -> Dict[str, Any]:
        exists, refusal = await self._file_exists_or_refusal(self._todo_path)
        if refusal:
            return refusal
        if not exists:
            return {"status": "success", "todos": []}
        rf = await self.agent.execute_tool("read_file", {"path": self._todo_path})
        refusal = _forward_refusal(rf, self._todo_path)
        if refusal:
            return refusal
        raw = (rf or {}).get("content", "") if isinstance(rf, dict) else ""
        try:
            data = json.loads(raw) if raw else []
        except Exception:
            data = []
        if not isinstance(data, list):
            data = []
        return {"status": "success", "todos": data}

    async def _todo_write(self, args: Dict[str, Any]) -> Dict[str, Any]:
        todos = args.get("todos")
        if not isinstance(todos, list):
            return {"status": "error", "error": "todos must be a list"}
        try:
            mkdir_res = await self.agent.execute_tool(
                "run_command", {"command": "mkdir -p .AppFactory", "cwd": "/workdir"}
            )
        except Exception as exc:
            return {
                "status": "error",
                "path": self._todo_path,
                "error": str(exc) or f"{type(exc).__name__} (no message)",
                "error_type": "unavailable",
            }
        # Typed infra on mkdir must reach the gate; do not mask with a later edit success.
        if isinstance(mkdir_res, dict) and (
            mkdir_res.get("error_type") or mkdir_res.get("outcome_unknown")
        ):
            out: Dict[str, Any] = {
                "status": "error",
                "path": self._todo_path,
                "error": str(
                    mkdir_res.get("error")
                    or mkdir_res.get("stderr")
                    or "mkdir .AppFactory failed"
                ),
            }
            if mkdir_res.get("error_type"):
                out["error_type"] = mkdir_res["error_type"]
            if mkdir_res.get("outcome_unknown"):
                out["outcome_unknown"] = mkdir_res["outcome_unknown"]
            return out
        payload = json.dumps(todos, ensure_ascii=False, indent=2)
        res = await self.agent.execute_tool(
            "edit_file",
            {
                "path": self._todo_path,
                "content": payload + "\n",
                "_creator": args.get("_creator"),
                "_run_id": args.get("_run_id"),
            },
        )
        refusal = _forward_refusal(res, self._todo_path)
        if refusal:
            return refusal
        return {"status": "success", "path": self._todo_path}

    async def _task(self, args: Dict[str, Any]) -> Dict[str, Any]:
        logger.warning(
            "[DISPATCH] tool='task' is deprecated; use 'delegate_to_agent' for full sub-agent capabilities"
        )
        role = str(args.get("role") or "").strip()
        prompt = str(args.get("prompt") or "").strip()
        if not role or not prompt:
            return {"status": "error", "error": "Missing role or prompt"}

        sys_map = {
            "researcher": "You are a focused researcher. Return concise findings and sources.",
            "doc_reader": "You read documentation and extract precise, actionable details.",
            "test_runner": "You propose minimal test commands and interpret failures.",
            "code_reviewer": "You review code changes for correctness and edge cases.",
        }
        sys = sys_map.get(role, "You are a helpful specialized worker.")

        llm = getattr(self.agent, "llm_client", None)
        if not llm:
            return {"status": "error", "error": "LLM client not available"}

        try:
            resp = await self.agent.call_llm(
                messages=[
                    {"role": "system", "content": sys},
                    {"role": "user", "content": prompt},
                ],
                model=getattr(self.agent, "model", None) or DEFAULT_AGENT_MODEL,
                temperature=0.2,
            )
        except Exception as e:
            return {"status": "error", "error": str(e)}

        content = resp if isinstance(resp, str) else (resp or {}).get("content", "")
        return {"status": "success", "content": content}

    async def _delegate_to_agent(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return await DelegationManager(self.agent).delegate_to_agent(args)

    async def _context_read(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Read a logical SharedContext key for the current project."""
        key = str(args.get("key") or "").strip()
        if not key:
            return {"status": "error", "error": "Missing key"}

        self._warn_if_context_read_outside_contract(key)
        shared_context = getattr(self.agent, "shared_context", None)
        if not shared_context:
            return {"status": "error", "error": "shared_context not available"}

        reader = getattr(shared_context, "read_context_key_async", None)
        fallback_reader = getattr(shared_context, "read_context_key", None)
        if callable(reader):
            missing = object()
            value = await reader(key, default=missing)
        elif callable(fallback_reader):
            missing = object()
            value = fallback_reader(key, default=missing)
        else:
            return {"status": "error", "error": "shared_context does not support logical reads"}

        found = value is not missing
        return {
            "status": "success",
            "key": key,
            "found": found,
            "value": None if not found else value,
        }

    async def _context_write(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Write a logical SharedContext key for the current project."""
        key = str(args.get("key") or "").strip()
        if not key:
            return {"status": "error", "error": "Missing key"}
        if "value" not in args:
            return {"status": "error", "error": "Missing value"}

        self._warn_if_context_write_outside_contract(key)
        shared_context = getattr(self.agent, "shared_context", None)
        if not shared_context:
            return {"status": "error", "error": "shared_context not available"}

        writer = getattr(shared_context, "write_context_key", None)
        if not callable(writer):
            return {"status": "error", "error": "shared_context does not support logical writes"}

        value = args.get("value")
        task = getattr(self.agent, "current_task", None)
        schema = task.get(TaskSchema.OUTPUT_SCHEMA) if isinstance(task, dict) else None
        writes = TaskSchema.get_writes(task) if isinstance(task, dict) else None
        preserve_json_strings = isinstance(schema, dict) and key in (writes or [])
        if preserve_json_strings and len(writes) == 1:
            try:
                error = validate_phase_output(schema, value)
                if error is not None and isinstance(value, str):
                    try:
                        parsed = json.loads(value)
                    except (ValueError, TypeError):
                        parsed = None
                    if isinstance(parsed, (dict, list)):
                        parsed_error = validate_phase_output(schema, parsed)
                        if parsed_error is None:
                            value, error = parsed, None
                if error is not None:
                    path = error["path"] or "/"
                    return {
                        "status": "error",
                        "key": key,
                        "error": (
                            f"Phase output schema violation at {path}: "
                            f"expected {error['expected']}, got {error['got']}"
                        ),
                    }
            except PhaseOutputSchemaError as exc:
                return {
                    "status": "error",
                    "key": key,
                    "error": f"Invalid phase output schema: {exc}",
                }

        try:
            if preserve_json_strings:
                await writer(key, value, preserve_json_strings=True)
            else:
                await writer(key, value)
        except Exception as exc:
            logger.warning(
                "[CONTEXT_TOOL] write_failed agent=%s key=%s error=%s",
                getattr(self.agent, "agent_id", "unknown"),
                key,
                exc,
            )
            return {"status": "error", "key": key, "error": str(exc)}

        return {"status": "success", "key": key, "value": value}

    def _warn_if_context_read_outside_contract(self, key: str) -> None:
        """Log soft contract drift without blocking dynamic context access."""
        task = getattr(self.agent, "current_task", None)
        if not isinstance(task, dict) or not TaskSchema.has_reads(task):
            return
        reads = TaskSchema.get_reads(task) or []
        if FULL_CONTEXT_READS_TOKEN in reads or key in reads:
            return
        logger.warning(
            "[CONTEXT_TOOL] agent=%s key=%s declared_reads=%s - read outside declared reads",
            getattr(self.agent, "agent_id", "unknown"),
            key,
            reads,
        )

    def _warn_if_context_write_outside_contract(self, key: str) -> None:
        """Log soft contract drift without blocking dynamic context writes."""
        task = getattr(self.agent, "current_task", None)
        if not isinstance(task, dict) or not TaskSchema.has_writes(task):
            return
        writes = TaskSchema.get_writes(task) or []
        if key in writes:
            return
        logger.warning(
            "[CONTEXT_TOOL] agent=%s key=%s declared_writes=%s - write outside declared writes",
            getattr(self.agent, "agent_id", "unknown"),
            key,
            writes,
        )

    async def _mcp_build_from_sandbox(self, args: Dict[str, Any]) -> Dict[str, Any]:
        shared_context = getattr(self.agent, "shared_context", None)
        storage = getattr(shared_context, "storage", None) if shared_context else None
        project_id = getattr(shared_context, "project_id", None) if shared_context else None
        if not storage or not isinstance(project_id, str) or not project_id.strip():
            return {
                "status": "error",
                "error": "storage or shared_context.project_id not available",
            }
        sandbox_path = args.get("sandbox_path")
        server_id = args.get("server_id")
        mode = args.get("mode")
        if not sandbox_path or not server_id or not mode:
            return {
                "status": "error",
                "error": "Missing sandbox_path, server_id, or mode",
            }

        async def list_files(path: str):
            with fan_out_calls():
                return await self.agent.execute_tool("list_files", {"path": path})

        async def read_file(path: str):
            return await self.agent.execute_tool("read_file", {"path": path})

        async def read_bytes(path: str):
            manager = getattr(
                getattr(self.agent, "mcp_executor", None), "container_manager", None
            )
            if manager is None:
                return {
                    "status": "error",
                    "error": "container_manager not available for binary pack",
                }
            try:
                data = await manager.read_file_bytes_from_container(project_id, path)
                return {"status": "success", "content": data}
            except Exception as exc:
                return {"status": "error", "error": str(exc)}

        from tools.mcp_sandbox_package_build import build_mcp_from_sandbox

        return await build_mcp_from_sandbox(
            storage=storage,
            project_id=project_id,
            sandbox_path=str(sandbox_path),
            server_id=str(server_id),
            mode=str(mode),
            list_files=list_files,
            read_file=read_file,
            read_bytes=read_bytes,
            dockerfile_relative_path=args.get("dockerfile_relative_path"),
            container_port=args.get("container_port"),
            endpoint_path=args.get("endpoint_path"),
            force_rebuild=bool(args.get("force_rebuild") or False),
        )

    async def _mcp_probe_built_image(self, args: Dict[str, Any]) -> Dict[str, Any]:
        shared_context = getattr(self.agent, "shared_context", None)
        storage = getattr(shared_context, "storage", None) if shared_context else None
        project_id = getattr(shared_context, "project_id", None) if shared_context else None
        if not storage or not isinstance(project_id, str) or not project_id.strip():
            return {
                "status": "error",
                "error": "storage or shared_context.project_id not available",
            }
        image_tag = args.get("image_tag")
        server_id = args.get("server_id")
        mode = args.get("mode")
        tool_name = args.get("tool_name")
        if not image_tag or not server_id or not mode or not tool_name:
            return {
                "status": "error",
                "error": "Missing image_tag, server_id, mode, or tool_name",
            }
        from tools.mcp_image_tool_probe import probe_mcp_tool_on_built_image

        return await probe_mcp_tool_on_built_image(
            storage=storage,
            project_id=project_id,
            image_tag=str(image_tag),
            server_id=str(server_id),
            mode=str(mode),
            tool_name=str(tool_name),
            arguments=args.get("arguments"),
            container_port=args.get("container_port"),
            endpoint_path=args.get("endpoint_path"),
            timeout_seconds=args.get("timeout_seconds"),
        )

    async def _generate_image(self, args: Dict[str, Any]) -> Dict[str, Any]:
        from tools.image_generation import generate_image_tool

        return await generate_image_tool(self.agent, args, round_model=self.round_model)

    async def _deploy_from_artifacts(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Call deploy_service.deploy_from_artifacts_prod; used by deploy GenericAgent."""
        logger.info(f"[DEPLOY] [DISPATCH] _deploy_from_artifacts called: deploy_slug={args.get('deploy_slug')}, has_deploy_spec={args.get('deploy_spec') is not None}")
        deploy_service = getattr(self.agent, "deploy_service", None)
        shared_context = getattr(self.agent, "shared_context", None)
        if not deploy_service or not shared_context:
            logger.warning(f"[DEPLOY] [DISPATCH] deploy_from_artifacts: deploy_service or shared_context missing")
            return {"status": "error", "error": "deploy_service or shared_context not available"}
        project_id = getattr(shared_context, "project_id", None) or "unknown"
        deploy_slug = args.get("deploy_slug")
        if not deploy_slug:
            logger.warning(f"[DEPLOY] [DISPATCH] deploy_from_artifacts: Missing deploy_slug")
            return {"status": "error", "error": "Missing deploy_slug"}
        target_namespace = args.get("target_namespace") or "AppFactory-apps"
        deploy_spec = args.get("deploy_spec")
        try:
            result = await deploy_service.deploy_from_artifacts_prod(
                project_id=project_id,
                shared_context=shared_context,
                deploy_slug=deploy_slug,
                target_namespace=target_namespace,
                deploy_spec=deploy_spec,
            )
            logger.info(f"[DEPLOY] [DISPATCH] _deploy_from_artifacts done: project_id={project_id}, result_keys={list(result.keys()) if isinstance(result, dict) else type(result).__name__}")
            # Normalize result: always produce stable deploy_status + error so
            # the orchestrator gets a predictable contract regardless of how
            # deploy_service.deploy_from_artifacts_prod responds.
            status_str = result.get("deploy_status") if isinstance(result, dict) else None
            deployment = (result.get("deployment") if isinstance(result, dict) else None) or {}
            image_ref = deployment.get("image_ref")
            deploy_status = "succeeded" if status_str == "succeeded" else "failed"
            err_obj = result.get("error") if isinstance(result, dict) else None
            error = (err_obj.get("message") or err_obj.get("error") or "") if isinstance(err_obj, dict) else (err_obj or "")

            return {
                "status": "success",
                "deploy_status": deploy_status,
                "error": error,
                "image_ref": image_ref,
                "result": result,
            }
        except Exception as e:
            logger.exception(f"[DEPLOY] [DISPATCH] deploy_from_artifacts failed: {e}")
            return {
                "status": "error",
                "deploy_status": "failed",
                "error": str(e),
                "image_ref": None,
            }

    async def _detect_stack(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Detect project stack from ArtifactStore artifacts; used by deploy GenericAgent."""
        logger.info(f"[DEPLOY] [DISPATCH] _detect_stack called")
        shared_context = getattr(self.agent, "shared_context", None)
        if not shared_context:
            logger.warning(f"[DEPLOY] [DISPATCH] _detect_stack: shared_context not available")
            return {"status": "error", "error": "shared_context not available"}
        project_id = getattr(shared_context, "project_id", None)
        if not isinstance(project_id, str) or not project_id.strip():
            logger.warning("[DEPLOY] [DISPATCH] _detect_stack: shared_context.project_id missing")
            return {"status": "error", "error": "shared_context.project_id missing"}
        file_artifacts = await self._load_artifacts_from_store(project_id)
        # Fallback: when ArtifactStore is empty or unavailable, inspect representative files
        # from the current workdir so deploy tooling can still make progress locally.
        if not file_artifacts:
            try:
                candidates = [
                    "package.json",
                    "pnpm-lock.yaml",
                    "yarn.lock",
                    "package-lock.json",
                    "pyproject.toml",
                    "requirements.txt",
                    "Pipfile",
                    "poetry.lock",
                    "setup.py",
                    "go.mod",
                    "Cargo.toml",
                    "pom.xml",
                    "build.gradle",
                    "build.gradle.kts",
                    "composer.json",
                    "Dockerfile",
                ]
                found: List[str] = []

                # Prefer repo root matches first
                for name in candidates:
                    if await self._file_exists(name) is True:
                        found.append(name)
                        if len(found) >= 8:
                            break

                # If nothing at root, scan for common subpaths (frontend/, backend/, app/, src/)
                if not found:
                    wanted = set(candidates)
                    for p in await self._walk_files("."):
                        base = p.replace("\\", "/").rsplit("/", 1)[-1]
                        if base in wanted:
                            found.append(p)
                            if len(found) >= 8:
                                break

                for p in found:
                    rf = await self.agent.execute_tool("read_file", {"path": p})
                    content = (rf or {}).get("content") if isinstance(rf, dict) else None
                    if not isinstance(content, str) or not content:
                        continue
                    # Prevent huge files from overwhelming detection
                    if len(content) > 200_000:
                        content = content[:200_000]
                    file_artifacts.append({"path": p, "content": content})

                if not file_artifacts:
                    logger.warning(
                        f"[DEPLOY] [DISPATCH] _detect_stack: no artifacts in ArtifactStore and no representative files found in workdir"
                    )
            except Exception as e:
                logger.warning(f"[DEPLOY] [DISPATCH] _detect_stack fallback failed: {e}")
        detection = detect_stack(file_artifacts)
        logger.info(f"[DEPLOY] [DISPATCH] _detect_stack done: stack={getattr(detection, 'stack', None)}, details_keys={list(detection.details.keys()) if getattr(detection, 'details', None) else None}")
        return {"status": "success", "stack": detection.stack, "details": detection.details}

    async def _analyze_and_repair(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Run repair logic on deploy failure diagnostics; used by deploy GenericAgent."""
        attempt = int(args.get("attempt", 1)) if args.get("attempt") is not None else 1
        logger.info(f"[DEPLOY] [DISPATCH] _analyze_and_repair called: attempt={attempt}, has_diagnostics={args.get('diagnostics') is not None}")
        llm_client = getattr(self.agent, "llm_client", None)
        shared_context = getattr(self.agent, "shared_context", None)
        diagnostics = args.get("diagnostics")
        if not isinstance(diagnostics, dict):
            logger.warning(f"[DEPLOY] [DISPATCH] _analyze_and_repair: Missing or invalid diagnostics")
            return {"status": "error", "error": "Missing or invalid diagnostics"}
        if not llm_client or not shared_context:
            logger.warning(f"[DEPLOY] [DISPATCH] _analyze_and_repair: llm_client or shared_context not available")
            return {"status": "error", "error": "llm_client or shared_context not available"}
        storage = self._resolve_storage()
        try:
            applied, needs_delegation = await analyze_and_repair(
                llm_client,
                shared_context,
                diagnostics,
                attempt,
                storage=storage,
                agent_id=getattr(self.agent, "agent_id", None),
            )
            logger.info(f"[DEPLOY] [DISPATCH] _analyze_and_repair done: applied={applied}, needs_delegation={needs_delegation}")
            return {
                "status": "success",
                "applied": applied,
                "needs_delegation": needs_delegation,
            }
        except Exception as e:
            logger.exception(f"[DEPLOY] [DISPATCH] analyze_and_repair failed: {e}")
            return {"status": "error", "error": str(e)}

    def _resolve_storage(self):
        """Resolve the storage backend from the agent or its deploy service."""
        storage = getattr(self.agent, "storage", None)
        if storage is not None:
            return storage
        deploy_service = getattr(self.agent, "deploy_service", None)
        return getattr(deploy_service, "storage", None)

    async def _load_artifacts_from_store(self, project_id: str) -> List[Dict[str, Any]]:
        """Load file artifacts for deploy tools from ArtifactStore."""
        storage = self._resolve_storage()
        if storage is None:
            logger.warning(
                "[DEPLOY] [DISPATCH] project_id=%s storage_available=false - ArtifactStore unavailable",
                project_id,
            )
            return []

        try:
            artifact_store = ArtifactStore(storage)
            await artifact_store.initialize()
        except Exception as exc:
            logger.warning(
                "[DEPLOY] [DISPATCH] project_id=%s storage_init_failed=true error=%s - failed to initialize ArtifactStore",
                project_id,
                exc,
            )
            return []
        if artifact_store.collection is None:
            logger.warning(
                "[DEPLOY] [DISPATCH] project_id=%s artifact_store_ready=false - file_artifacts collection unavailable",
                project_id,
            )
            return []

        try:
            artifacts = await artifact_store.get_all_files(project_id)
        except Exception as exc:
            logger.warning(
                "[DEPLOY] [DISPATCH] project_id=%s load_failed=true error=%s - failed to load file artifacts",
                project_id,
                exc,
            )
            return []
        file_artifacts: List[Dict[str, Any]] = []
        for artifact in artifacts:
            path = (artifact.get("path") or "").strip()
            content = artifact.get("content")
            if not path or not isinstance(content, str):
                continue
            file_artifacts.append({"path": path, "content": content})

        logger.info(
            "[DEPLOY] [DISPATCH] project_id=%s artifacts=%d - loaded artifacts from ArtifactStore",
            project_id,
            len(file_artifacts),
        )
        return file_artifacts

    async def _file_exists_or_refusal(
        self, path: str
    ) -> Tuple[Optional[bool], Optional[Dict[str, Any]]]:
        """(exists, None) when listing answered; (None, error) only on typed infra.

        Domain listing misses (missing parent dir, SandboxListingError without
        error_type) are exists=False — same soft-fail as create_file — so nested
        create and first todo_read still work. Typed infra must still refuse.
        """
        try:
            norm = workspace_path(path)
        except ValueError as e:
            return None, {"status": "error", "path": path, "error": str(e)}
        parent, name = _split_parent(norm)
        lf = await self.agent.execute_tool("list_files", {"path": parent or "."})
        if not isinstance(lf, dict):
            return None, {
                "status": "error",
                "path": path,
                "error": "could not verify whether the file exists (listing failed)",
                "outcome_unknown": True,
            }
        if lf.get("error_type") or lf.get("outcome_unknown"):
            out: Dict[str, Any] = {
                "status": "error",
                "path": path,
                "error": str(
                    lf.get("error")
                    or "could not verify whether the file exists (listing failed)"
                ),
            }
            if lf.get("error_type"):
                out["error_type"] = lf["error_type"]
            if lf.get("outcome_unknown"):
                out["outcome_unknown"] = lf["outcome_unknown"]
            return None, out
        files = lf.get("files", [])
        for entry in files or []:
            if not isinstance(entry, str):
                continue
            s = entry.rstrip("/")
            base = s.rsplit("/", 1)[-1]
            if base == name:
                return True, None
        return False, None

    async def _file_exists(self, path: str) -> Optional[bool]:
        exists, _ = await self._file_exists_or_refusal(path)
        return exists

    async def _listed_as_folder(self, path: str) -> bool:
        try:
            parent, name = _split_parent(workspace_path(path))
        except ValueError:
            return False
        lf = await self.agent.execute_tool("list_files", {"path": parent or "."})
        entries = lf.get("files") if isinstance(lf, dict) else None
        return any(
            isinstance(entry, str)
            and entry.endswith("/")
            and entry.rstrip("/").rsplit("/", 1)[-1] == name
            for entry in entries or []
        )

    async def _walk_files(
        self, root: str, *, unreadable_folders: Optional[List[Dict[str, str]]] = None
    ) -> List[str]:
        start = root or "."
        queue: List[str] = [start]
        visited: Set[str] = set()
        out: List[str] = []

        while queue and len(out) < _MAX_WALK_FILES:
            d = queue.pop(0)
            if d in visited:
                continue
            visited.add(d)

            with fan_out_calls():
                lf = await self.agent.execute_tool("list_files", {"path": d})
            listing_failed = isinstance(lf, dict) and (
                lf.get("status") == "error"
                or lf.get("error_type")
                or lf.get("outcome_unknown")
            )
            if listing_failed:
                is_infra = bool(lf.get("error_type") or lf.get("outcome_unknown"))
                # The walk enters only folders their parent listed, by names the file tools open
                # as listed, so below the root any failure but a refused name may be the sandbox
                # failing; skipping the folder would report everything under it as absent.
                if d != start:
                    if is_infra or not lf.get("unreadable_name"):
                        raise SearchPathError(
                            f"could not list {d}: {lf.get('error') or 'no reason given'}",
                            error_type=lf.get("error_type"),
                            outcome_unknown=lf.get("outcome_unknown"),
                        )
                    if unreadable_folders is not None:
                        unreadable_folders.append(
                            {"path": d, "error": str(lf.get("error") or f"could not list {d}")}
                        )
                    continue
                if is_infra:
                    raise _search_path_error_from_tool(lf, f"could not list {d}")
                # The root is not a directory. Reading one named file is the
                # obvious thing to ask for, so read it and search that; only a
                # root we cannot open at all is worth refusing over. An
                # unreadable path reads back empty — the sandbox error is not
                # handed back as content — so empty content here means refuse.
                rf = await self.agent.execute_tool("read_file", {"path": d})
                if isinstance(rf, dict) and (
                    rf.get("status") == "error"
                    or rf.get("error_type")
                    or rf.get("outcome_unknown")
                ):
                    typed = rf.get("error_type") or rf.get("outcome_unknown")
                    # For a folder, the listing's error says what to do; the read's does not.
                    if not typed and await self._listed_as_folder(d):
                        raise _search_path_error_from_tool(lf, f"could not list {d}")
                    raise _search_path_error_from_tool(
                        rf, str(lf.get("error") or f"could not read {d}")
                    )
                if isinstance(rf, dict) and rf.get("content"):
                    return [d]
                raise _search_path_error_from_tool(lf, f"could not read {d}")
            entries = (lf or {}).get("files", []) if isinstance(lf, dict) else []

            for entry in entries or []:
                if not isinstance(entry, str) or not entry.strip("/ "):
                    continue
                p = _join(d, entry)
                low = p.lower()

                # Matched on any segment, not just the root: a nested .git or
                # vendored node_modules used to be filtered out downstream by
                # the extension whitelist, and nothing filters it now.
                if "/.git/" in low or low.startswith(".git/"):
                    continue
                if "/node_modules/" in low or low.startswith("node_modules/"):
                    continue
                if "/__pycache__/" in low or low.startswith("__pycache__/"):
                    continue
                # Saved tool results are searched in bash: walking them here
                # would download every saved response into the backend.
                if in_tool_results(p.rstrip("/")):
                    continue

                # The listing marks a directory with a trailing slash. The old
                # test was "does the name contain a dot", which sent Makefile,
                # LICENSE and every extensionless file down the directory
                # branch — a failing round trip each, then silently dropped.
                if p.endswith("/"):
                    child = p.rstrip("/")
                    if child and child not in visited:
                        refused = _folder_name_refusal(child)
                        if refused is None:
                            queue.append(child)
                        elif unreadable_folders is not None:
                            unreadable_folders.append({"path": child, "error": refused})
                    continue

                out.append(p)
                if len(out) >= _MAX_WALK_FILES:
                    break

        return out


def _folder_name_refusal(path: str) -> Optional[str]:
    # execd lists U+FFFD in place of name bytes that are not UTF-8, so this is not the real name.
    if "\ufffd" in posixpath.basename(path):
        parent = shlex.quote(posixpath.dirname(path) or ".")
        return (
            f"{path}: refused, because its name is not UTF-8, so the file tools cannot open it "
            f"by the name they list. See its real name in bash with ls -b {parent}"
        )
    # workspace_path turns a backslash into a separator, strips edge spaces and refuses a
    # drive-like "C:", so for such a name the file tools would list another folder or none.
    try:
        kept = posixpath.basename(workspace_path(path)) == posixpath.basename(path)
    except ValueError:
        kept = False
    if kept:
        return None
    quoted = shlex.quote(path)
    return (
        f"{path}: refused, because the file tools would read this name as another path or "
        f"reject it. Handle this name in bash, in single quotes: {quoted} "
        f"(list it with ls {quoted}, or run a command in it with cd {quoted} && ...)"
    )


def _join(dir_path: str, entry: str) -> str:
    d = (dir_path or ".").rstrip("/")
    e = entry.lstrip("/")
    if d in ("", "."):
        return e
    if e.startswith(d + "/"):
        return e
    return f"{d}/{e}"


def _split_parent(path: str) -> Tuple[str, str]:
    return split_workspace_parent(path.strip().rstrip("/") or path)
