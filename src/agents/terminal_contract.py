"""Generation outcome vs task outcome — typed infra veto, no shell parsing.

generation_succeeded / task_report / unrecovered workspace infra / usable final
are separate checks. Domain payload fields other than task_report are ignored.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from schemas import ResultSchema, TaskStatus
from schemas.infra_error import InfraErrorType

logger = logging.getLogger(__name__)

# None kept successful so status-less providers/proxies do not regress every run.
SUCCESSFUL_STOP_REASONS = frozenset({None, "stop", "tool_calls", "function_call"})
TASK_REPORT_KEY = "task_report"
_TASK_REPORT_SUCCESS_OUTCOMES = frozenset(
    {"completed", "success", "ok", "passed"}
)
_NON_TERMINAL_DOMAIN_TASK_REPORT_OUTCOMES = frozenset({"needs_review"})

_PASSED_TOOL_STATUS = frozenset({"success", "ok", "completed", "passed"})
_FAILED_TOOL_STATUS = frozenset({"error", "failed"})
_INFRA_ERROR_TYPES = frozenset(member.value for member in InfraErrorType)
_WORKSPACE_INFRA_TOOLS = frozenset(
    {
        "bash",
        "run_command",
        "create",
        "edit",
        "create_file",
        "edit_file",
        "write_file",
        "delete_file",
        "find_replace_in_file",
        "apply_patch",
        "read",
        "read_file",
        "glob",
        "grep",
        "list_files",
        "todo_write",
        # Sandbox-mutating downloads: ceiling timeout must veto COMPLETED.
        "archive_fetch",
        "attachment_fetch",
        "tenant_artifact_fetch",
        "attachment_upload_from_sandbox",
    }
)
# bash/run_command share one recovery key (any later passed call clears pending).
_BASH_INFRA_TOOLS = frozenset({"bash", "run_command"})
_FETCH_INFRA_TOOLS = frozenset(
    {"archive_fetch", "attachment_fetch", "tenant_artifact_fetch"}
)
_PATH_SCOPED_INFRA_TOOLS = _WORKSPACE_INFRA_TOOLS - _BASH_INFRA_TOOLS
# Mutations of the same path recover each other (create timeout + edit success).
# Read/search stay name-scoped so a successful read cannot clear a write timeout.
# delete_file is workspace infra but not write-recovery: removing a path is not
# proof that a timed-out create/edit landed on disk.
_WRITE_INFRA_TOOLS = frozenset(
    {
        "create",
        "edit",
        "create_file",
        "edit_file",
        "write_file",
        "find_replace_in_file",
        "apply_patch",
        "todo_write",
    }
)


def generation_succeeded(
    *,
    stop_reason: Optional[str],
    provider_error: Optional[str],
) -> bool:
    if (provider_error or "").strip():
        return False
    if stop_reason == "cancelled":
        return False
    return stop_reason in SUCCESSFUL_STOP_REASONS


def extract_task_report(parsed_output: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(parsed_output, dict):
        return None
    report = parsed_output.get(TASK_REPORT_KEY)
    if isinstance(report, dict) and "outcome" in report:
        return report
    inner = parsed_output.get("final_output")
    if isinstance(inner, dict):
        report = inner.get(TASK_REPORT_KEY)
        if isinstance(report, dict) and "outcome" in report:
            return report
    if isinstance(inner, str):
        try:
            from utils.llm_json import parse_llm_json_object

            obj = parse_llm_json_object(inner)
        except Exception:
            return None
        if isinstance(obj, dict):
            report = obj.get(TASK_REPORT_KEY)
            if isinstance(report, dict) and "outcome" in report:
                return report
    return None


def _exit_code_ok(result: Dict[str, Any]) -> bool:
    code = result.get("exit_code")
    return code is None or code == 0 or code == "0"


def _result_is_infra_failure(result: Any) -> bool:
    """True only when the tool itself marked infra — never stderr word-scan."""
    if not isinstance(result, dict):
        return False
    if result.get("outcome_unknown"):
        return True
    err_type = str(result.get("error_type") or "").strip()
    return err_type in _INFRA_ERROR_TYPES


def _reports_failure(payload: Any) -> bool:
    return isinstance(payload, dict) and (
        str(payload.get("status") or "").lower() in _FAILED_TOOL_STATUS
        or payload.get("isError") is True
    )


def tool_result_outcome(result: Any) -> str:
    if not isinstance(result, dict):
        return "failed"
    if _result_is_infra_failure(result):
        return "error"
    # An MCP tool whose structuredContent says it failed arrives as a top-level
    # success with the failure in ``data`` (see mcp_result_content.assemble_result).
    if (
        _reports_failure(result)
        or _reports_failure(result.get("data"))
        or not _exit_code_ok(result)
    ):
        return "failed"
    if str(result.get("status") or "").lower() in _PASSED_TOOL_STATUS:
        return "passed"
    return "not_run"


def tool_result_succeeded(result: Any, *, log: bool = True) -> bool:
    """True only for a confirmed successful tool payload (ADR 0021)."""
    outcome = tool_result_outcome(result)
    if outcome == "passed":
        return True
    # Journal adapter logs; SSE adapter passes log=False so one tool call ≠ two lines.
    if log:
        if not isinstance(result, dict):
            logger.info("[TOOL_STATUS] success=false reason=non_dict")
        elif outcome == "not_run":
            logger.info(
                "[TOOL_STATUS] success=false reason=unrecognized status=%r",
                result.get("status"),
            )
    return False


def journal_status_for_tool_result(result: Any) -> str:
    """External ledger status: only ``ok`` | ``error`` (domain-fail → error)."""
    return "ok" if tool_result_succeeded(result) else "error"


def sse_status_for_tool_result(result: Any) -> str:
    """Streaming event status: only ``completed`` | ``error`` (not journal strings)."""
    return "completed" if tool_result_succeeded(result, log=False) else "error"


def _normalize_tool_path(path: str) -> str:
    """One canonical form for infra recovery keys (./a.py and /workdir/a.py are the same)."""
    raw = (path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    p = raw
    if p.startswith("./"):
        p = p[2:]
    # Sandbox paths are workdir-relative in tool args; absolute /workdir/... is
    # the same file after a retry that copy-pasted the error path.
    if p == "/workdir" or p == "workdir":
        return "."
    for prefix in ("/workdir/", "workdir/"):
        if p.startswith(prefix):
            p = p[len(prefix) :]
            break
    p = p.rstrip("/")
    return p or "."


def _tool_event_path(ev: Dict[str, Any]) -> str:
    args = ev.get("args")
    if isinstance(args, dict):
        path = _normalize_tool_path(
            str(args.get("path") or args.get("target_file") or args.get("file") or "")
        )
        if path:
            return path
    result = ev.get("result")
    if isinstance(result, dict):
        return _normalize_tool_path(str(result.get("path") or ""))
    return ""


def _tool_event_fetch_key(ev: Dict[str, Any]) -> str:
    """Identity for fetch recovery: ref/attachment id first, else dest path.

    Success payloads often include a sandbox path; timeout payloads usually only
    have the ref id in args — prefer the stable id so retry clears pending.
    """
    args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
    result = ev.get("result") if isinstance(ev.get("result"), dict) else {}
    for key in ("ref_id", "attachment_id", "artifact_id", "id"):
        val = str(args.get(key) or result.get(key) or "").strip()
        if val:
            return val
    return _tool_event_path(ev)


def _tool_event_attachment_id(ev: Dict[str, Any]) -> str:
    args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
    result = ev.get("result") if isinstance(ev.get("result"), dict) else {}
    return str(args.get("attachment_id") or result.get("attachment_id") or "").strip()


def _infra_pending_key(name: str, ev: Dict[str, Any]) -> str:
    if name in _BASH_INFRA_TOOLS:
        return "bash"
    if name not in _PATH_SCOPED_INFRA_TOOLS:
        return name
    if name in _FETCH_INFRA_TOOLS:
        ident = _tool_event_fetch_key(ev)
        return f"{name}:{ident}" if ident else name
    # read(attachment_id=…) timeouts stash the id in result.path; success returns
    # the sandbox file path. Prefer attachment_id so retry clears the same pending.
    if name in ("read", "read_file"):
        att = _tool_event_attachment_id(ev)
        if att:
            return f"read:att:{att}"
    path = _tool_event_path(ev)
    # glob/grep handlers default root to "."; omitted path in args must match.
    if name in ("glob", "grep") and not path:
        path = "."
    if not path:
        return name
    if name in _WRITE_INFRA_TOOLS:
        return f"write:{path}"
    return f"{name}:{path}"


def unrecovered_infra_detail(tool_events: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Pending workspace infra; cleared by a later pass of the same recovery key.

    bash/run_command recover each other on any later passed call.
    Write tools (not delete) recover each other on the same workdir-relative path.
    read(attachment_id=…) recovers on the attachment id (not the sandbox path).
    Other path-scoped tools recover only same name+path. Domain failed (nonzero
    exit, no error_type) does not clear pending.
    """
    pending: Dict[str, str] = {}
    for ev in tool_events:
        if not isinstance(ev, dict):
            continue
        result = ev.get("result")
        name = str(ev.get("name") or ev.get("tool") or "") or "tool"
        outcome = tool_result_outcome(result)
        is_infra = outcome == "error" or (
            isinstance(result, dict) and _result_is_infra_failure(result)
        )
        if is_infra:
            if name not in _WORKSPACE_INFRA_TOOLS:
                continue
            detail = ""
            if isinstance(result, dict):
                detail = str(
                    result.get("error")
                    or result.get("message")
                    or result.get("error_type")
                    or ""
                ).strip()
            key = _infra_pending_key(name, ev)
            pending[key] = f"{name}: {detail}" if detail else name
            continue
        if outcome != "passed":
            continue
        if name in _WORKSPACE_INFRA_TOOLS:
            pending.pop(_infra_pending_key(name, ev), None)
    if not pending:
        return None
    return next(iter(pending.values()))


def _has_usable_final_content(
    final_text: Optional[str],
    parsed_output: Any,
) -> bool:
    if (final_text or "").strip():
        return True
    if not isinstance(parsed_output, dict) or not parsed_output:
        return False
    if set(parsed_output.keys()) <= {"raw_output"}:
        raw = parsed_output.get("raw_output")
        if raw is None:
            return False
        if isinstance(raw, str):
            return bool(raw.strip())
        return bool(raw)
    return True


def apply_terminal_gate(
    *,
    final_text: str,
    parsed_output: Any,
    stop_reason: Optional[str],
    provider_error: Optional[str],
    tool_events: Sequence[Dict[str, Any]],
    reasoning: str,
    final_envelope: bool = True,
    inspect_task_report: bool = True,
) -> Dict[str, Any]:
    """Map generation + typed tool infra + optional task_report → task ResultSchema.

    Order: generation → task_report.failed → unrecovered workspace infra →
    usable final → COMPLETED. Domain JSON ``status`` is never read as task outcome.
    """
    gen = {
        "stop_reason": stop_reason,
        "error": (provider_error or None),
        "cancelled": stop_reason == "cancelled"
        or (provider_error or "").lower() == "cancelled",
    }
    report = extract_task_report(parsed_output)
    if not inspect_task_report and report is not None:
        outcome = str(report.get("outcome") or "").lower().strip()
        if outcome in _NON_TERMINAL_DOMAIN_TASK_REPORT_OUTCOMES:
            report = None

    if not generation_succeeded(stop_reason=stop_reason, provider_error=provider_error):
        detail = f"stop_reason={stop_reason}"
        if provider_error:
            detail = f"{detail}; provider_error={provider_error}"
        return ResultSchema.create(
            status=TaskStatus.FAILED,
            output=None,
            reasoning=f"{reasoning} - non-success generation ({detail})",
            error=provider_error,
            generation_outcome=gen,
        )

    if report is not None:
        outcome = str(report.get("outcome") or "").lower().strip()
        if outcome not in _TASK_REPORT_SUCCESS_OUTCOMES:
            msg = (
                report.get("message")
                or report.get("code")
                or (
                    f"structured task_report.outcome={outcome or 'missing'}"
                )
            )
            return ResultSchema.create(
                status=TaskStatus.FAILED,
                output=parsed_output
                if isinstance(parsed_output, dict)
                else {"final_output": final_text},
                reasoning=f"{reasoning} - structured task failure",
                error=str(msg),
                error_type="task_report_failed",
                generation_outcome=gen,
                task_failure={"code": report.get("code"), "message": msg},
            )

    infra = unrecovered_infra_detail(tool_events)
    if infra:
        return ResultSchema.create(
            status=TaskStatus.FAILED,
            output=parsed_output
            if isinstance(parsed_output, dict)
            else ({"final_output": final_text} if final_text else None),
            reasoning=f"{reasoning} - unrecovered tool failure ({infra})",
            error=infra,
            error_type="unrecovered_tool_failure",
            generation_outcome=gen,
        )

    if not _has_usable_final_content(final_text, parsed_output):
        return ResultSchema.create(
            status=TaskStatus.FAILED,
            output=None,
            reasoning=f"{reasoning} - no final content",
            error=provider_error,
            generation_outcome=gen,
        )

    if final_envelope:
        output: Any = {"final_output": final_text}
    else:
        output = (
            parsed_output
            if isinstance(parsed_output, dict)
            else {"raw_output": final_text}
        )
    return ResultSchema.create(
        status=TaskStatus.COMPLETED,
        output=output,
        reasoning=reasoning,
        generation_outcome=gen,
        task_failure=None,
    )


def _parsed_tool_args(raw_args: Any) -> Dict[str, Any]:
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except Exception:
        return {}
    return args if isinstance(args, dict) else {}


def tool_events_from_streaming_runner(rr: Any) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for tc in getattr(rr, "tool_calls", None) or []:
        events.append(
            {
                "name": getattr(tc, "name", None) or "",
                "call_id": getattr(tc, "call_id", None),
                "args": _parsed_tool_args(getattr(tc, "arguments", None) or ""),
                "result": getattr(tc, "result", None),
            }
        )
    return events


def tool_events_from_journal_pairs(
    pairs: Optional[Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Closed pairs only, the ones a resumed transcript replays."""
    events: List[Dict[str, Any]] = []
    for pair in pairs or []:
        call, result = pair.get("call"), pair.get("result")
        if not (call and result):
            continue
        data = call.get("data") or {}
        events.append(
            {
                "name": data.get("name") or "",
                "call_id": data.get("tool_call_id"),
                "args": _parsed_tool_args(data.get("arguments") or ""),
                "result": (result.get("data") or {}).get("result"),
            }
        )
    return events


def tool_events_from_simple_runner(rr: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ev in getattr(rr, "tool_results", None) or []:
        if isinstance(ev, dict):
            out.append(ev)
    return out
