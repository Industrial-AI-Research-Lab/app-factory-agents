from __future__ import annotations

import asyncio
import io
import logging
import zipfile
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from fastapi import HTTPException

from schemas.auth_schemas import role_level
from tools.mcp_dockerfile_finder import find_dockerfile_candidates
from tools.mcp_image_build_service import mcp_image_tag
from tools.mcp_package_storage import (
    claim_mcp_package_build_job,
    detail_after_build_gate_refusal,
    get_package_meta,
    new_upload_id,
    save_package_doc_unless_build_in_flight,
    update_package_meta_if_upload,
)
from tools.mcp_tool_ids import McpSegmentIdError
from tools.mcp_zip_build_policy import (
    assert_dockerfile_allowed_for_build,
    assert_dockerfile_in_package,
    normalize_endpoint_path,
    normalize_zip_build_mode,
    package_blocks_new_upload,
    package_rebuild_blocked,
    validate_container_port_for_mode,
)
from tools.mcp_zip_pipeline import package_lock, run_mcp_zip_build_job
from tools.mcp_zip_service import (
    MCP_ZIP_MAX_BYTES,
    MCP_ZIP_MAX_FILES,
    McpZipError,
    cleanup_prior_upload_extract,
    extract_mcp_zip,
    normalize_zip_import_server_id,
    upload_extract_dir,
)
from utils.project_paths import workspace_path

logger = logging.getLogger(__name__)

ListFilesFn = Callable[[str], Awaitable[Any]]
ReadFileFn = Callable[[str], Awaitable[Any]]
ReadBytesFn = Callable[[str], Awaitable[Any]]

_LOG_TAIL = 12000
_PIPELINE_OK = frozenset({"ready"})
_PIPELINE_DOMAIN_FAIL = frozenset({"blocked", "build_failed", "smoke_failed"})


def _err(refusal: str, message: str, **extra: Any) -> dict:
    out = {"status": "error", "error": message, "refusal_category": refusal}
    out.update(extra)
    return out


def _pipeline_result(build_status: str, **fields: Any) -> dict:
    # ADR 0021: domain failures are top-level error so journal/SSE/budget see them.
    top = "success" if build_status in _PIPELINE_OK else "error"
    out = {"status": top, "build_status": build_status}
    out.update({k: v for k, v in fields.items() if v is not None or k in {"error", "log_tail"}})
    return out


def _log(msg: str, **keys: Any) -> None:
    parts = " ".join(f"{k}={v}" for k, v in keys.items() if v is not None)
    logger.warning("[MCP_SANDBOX_BUILD] %s — %s", parts, msg) if keys else logger.warning(
        "[MCP_SANDBOX_BUILD] — %s", msg
    )


def _tool_failed(result: Any) -> bool:
    return isinstance(result, dict) and (
        result.get("status") == "error" or result.get("error_type") or result.get("outcome_unknown")
    )


def _http_detail(exc: HTTPException) -> str:
    return str(exc.detail)


def _join(dir_path: str, entry: str) -> str:
    d = (dir_path or ".").rstrip("/")
    e = entry.lstrip("/")
    if d in ("", "."):
        return e
    if e.startswith(d + "/"):
        return e
    return f"{d}/{e}"


def pick_auto_dockerfile_candidate(candidates: list) -> Optional[dict]:
    """Same rule as UI ``pickAutoDockerfileCandidate``."""
    if not isinstance(candidates, list) or len(candidates) != 1:
        return None
    only = candidates[0] if isinstance(candidates[0], dict) else None
    if not only:
        return None
    if (only.get("preflight_status") or "ready") == "blocked":
        return None
    return only


async def _assert_directory(path: str, list_files: ListFilesFn, read_file: ReadFileFn) -> Optional[dict]:
    lf = await list_files(path)
    if not _tool_failed(lf):
        return None
    is_infra = isinstance(lf, dict) and bool(lf.get("error_type") or lf.get("outcome_unknown"))
    if is_infra:
        return _err("pack_io", f"Sandbox path not found or not readable: '{path}'")
    rf = await read_file(path)
    if isinstance(rf, dict) and rf.get("content"):
        return _err("validation", f"Sandbox path is a file, not a directory: '{path}'")
    return _err("missing_path", f"Sandbox path not found or not readable: '{path}'")


async def _pack_walk(
    root: str, list_files: ListFilesFn, *, cap: int
) -> tuple[Optional[list[str]], Optional[dict]]:
    """Collect file paths. Exactly ``cap`` files with nothing left is OK; one more file → tree_too_large."""
    queue: list[str] = [root]
    visited: set[str] = set()
    out: list[str] = []
    while queue:
        d = queue.pop(0)
        if d in visited:
            continue
        visited.add(d)
        lf = await list_files(d)
        if _tool_failed(lf):
            is_infra = isinstance(lf, dict) and bool(lf.get("error_type") or lf.get("outcome_unknown"))
            if d == root:
                return None, _err(
                    "pack_io" if is_infra else "missing_path",
                    f"Sandbox path not found or not readable: '{root}'",
                )
            return None, _err("pack_io", f"could not list {d}")
        entries = (lf or {}).get("files", []) if isinstance(lf, dict) else []
        for entry in entries or []:
            if not isinstance(entry, str) or not entry.strip("/ "):
                continue
            p = _join(d, entry)
            low = p.lower()
            if "/.git/" in low or low.startswith(".git/"):
                continue
            if "/node_modules/" in low or low.startswith("node_modules/"):
                continue
            if "/__pycache__/" in low or low.startswith("__pycache__/"):
                continue
            if p.endswith("/"):
                child = p.rstrip("/")
                if child and child not in visited:
                    queue.append(child)
                continue
            if len(out) >= cap:
                return None, _err(
                    "tree_too_large",
                    f"Sandbox tree exceeds file cap ({cap}); refuse incomplete pack.",
                )
            out.append(p)
    return out, None


async def _pack_zip_bytes(
    root: str,
    paths: list[str],
    read_bytes: ReadBytesFn,
) -> tuple[Optional[bytes], Optional[dict]]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in paths:
            rb = await read_bytes(path)
            if _tool_failed(rb):
                return None, _err("pack_io", f"failed to read sandbox file: '{path}'")
            content = rb.get("content") if isinstance(rb, dict) else None
            if not isinstance(content, (bytes, bytearray)):
                return None, _err(
                    "pack_io",
                    f"sandbox pack requires raw bytes for '{path}' (got {type(content).__name__})",
                )
            rel = path
            if root not in (".", "") and path.startswith(root.rstrip("/") + "/"):
                rel = path[len(root.rstrip("/")) + 1 :]
            elif path == root:
                rel = Path(path).name
            rel = rel.replace("\\", "/").lstrip("/")
            if not rel or ".." in rel.split("/"):
                return None, _err("validation", f"invalid relative path in pack: '{path}'")
            zf.writestr(rel, bytes(content))
    raw = buf.getvalue()
    if len(raw) > MCP_ZIP_MAX_BYTES:
        return None, _err(
            "validation",
            f"zip exceeds max size ({MCP_ZIP_MAX_BYTES} bytes)",
        )
    return raw, None


async def _owner_gate(
    storage,
    project_id: str,
    *,
    denied_action: str = "MCP package build",
) -> tuple[Optional[dict], Optional[str], Optional[str]]:
    project = await storage.load_project(project_id)
    if not project:
        _log("project not found", project_id=project_id, refusal_category="project_not_found")
        return _err("project_not_found", "Project not found"), None, None
    tenant_id = str(project.get("tenant_id") or "__root__")
    if tenant_id in ("", "__default__"):
        tenant_id = "__root__"
    owner_id = project.get("created_by")
    if owner_id in (None, ""):
        _log("owner missing", project_id=project_id, refusal_category="owner_unresolvable")
        return (
            _err(
                "owner_unresolvable",
                f"Project has no resolvable owner (created_by missing); {denied_action} is denied",
            ),
            None,
            tenant_id,
        )
    owner_key = str(owner_id)
    if owner_key in ("system", "__system__"):
        _log("owner system", project_id=project_id, created_by=owner_key)
        return (
            _err(
                "owner_unresolvable",
                f"Project owner '{owner_key}' is not a user account; {denied_action} is denied",
            ),
            None,
            tenant_id,
        )
    user = await storage.get_user_by_id(owner_key)
    if not user:
        _log("owner not found", project_id=project_id, user_id=owner_key)
        return (
            _err(
                "owner_unresolvable",
                f"Project owner '{owner_key}' was not found; {denied_action} is denied",
            ),
            None,
            tenant_id,
        )
    if user.get("enabled", True) is False:
        _log("owner disabled", project_id=project_id, user_id=owner_key)
        return (
            _err(
                "owner_unresolvable",
                f"Project owner '{owner_key}' is disabled; {denied_action} is denied",
            ),
            None,
            tenant_id,
        )
    role = user.get("role", "viewer")
    if role_level(role) < role_level("tenant_admin"):
        _log("role denied", project_id=project_id, role=role, refusal_category="role_denied")
        return (
            _err(
                "role_denied",
                f"Project owner role '{role}' is below tenant_admin; {denied_action} is denied",
            ),
            None,
            tenant_id,
        )
    return None, owner_key, tenant_id


def _conflict_detail(status: Optional[str], *, force_rebuild: bool) -> str:
    if package_blocks_new_upload(status) or (
        package_rebuild_blocked(status, force_rebuild=force_rebuild)
        and str(status or "") in {"building", "image_ready", "smoke_running"}
    ):
        return "A build or smoke test is already in progress for this package"
    if force_rebuild:
        return "force_rebuild only applies when package status is ready"
    return "Package is already ready; set force_rebuild=true to run build and smoke again"


def _log_tail(meta: dict) -> str:
    return str(meta.get("build_log") or "")[-_LOG_TAIL:]


async def build_mcp_from_sandbox(
    *,
    storage,
    project_id: str,
    sandbox_path: str,
    server_id: str,
    mode: str,
    list_files: ListFilesFn,
    read_file: ReadFileFn,
    read_bytes: Optional[ReadBytesFn] = None,
    dockerfile_relative_path: Optional[str] = None,
    container_port: Optional[int] = None,
    endpoint_path: Optional[str] = None,
    force_rebuild: bool = False,
) -> dict:
    """Structured dict result; never raises HTTPException (domain outcomes use top-level status)."""
    gate_err, owner_id, tenant_id = await _owner_gate(storage, project_id)
    if gate_err:
        return gate_err
    assert tenant_id is not None and owner_id is not None

    async def _read_bytes(path: str) -> Any:
        if read_bytes is not None:
            return await read_bytes(path)
        rf = await read_file(path)
        if _tool_failed(rf) or not isinstance(rf, dict):
            return rf
        content = rf.get("content")
        if isinstance(content, (bytes, bytearray)):
            return rf
        if isinstance(content, str):
            return {**rf, "content": content.encode("utf-8")}
        return _err("pack_io", f"failed to read sandbox file: '{path}'")

    try:
        norm_path = workspace_path(sandbox_path)
    except ValueError as exc:
        _log("path validation", project_id=project_id, refusal_category="validation")
        return _err("validation", str(exc))

    try:
        sid = normalize_zip_import_server_id(server_id)
    except McpSegmentIdError as exc:
        return _err("validation", str(exc))

    async with package_lock(tenant_id, sid):
        existing = await get_package_meta(storage, tenant_id, sid) or {}
        if package_blocks_new_upload(existing.get("status")) or package_rebuild_blocked(
            existing.get("status"), force_rebuild=force_rebuild
        ):
            detail = _conflict_detail(existing.get("status"), force_rebuild=force_rebuild)
            _log("conflict before pack", project_id=project_id, server_id=sid, refusal_category="conflict")
            return _err("conflict", detail)

    dir_err = await _assert_directory(norm_path, list_files, read_file)
    if dir_err:
        _log(dir_err["error"], project_id=project_id, refusal_category=dir_err["refusal_category"])
        return dir_err

    paths, walk_err = await _pack_walk(norm_path, list_files, cap=MCP_ZIP_MAX_FILES)
    if walk_err:
        _log(walk_err["error"], project_id=project_id, refusal_category=walk_err["refusal_category"])
        return walk_err
    assert paths is not None
    if not paths:
        _log("empty dir", project_id=project_id, refusal_category="empty_dir")
        return _err("empty_dir", f"Sandbox directory is empty after ignore rules: '{norm_path}'")

    zip_bytes, zip_err = await _pack_zip_bytes(norm_path, paths, _read_bytes)
    if zip_err:
        _log(zip_err["error"], project_id=project_id, refusal_category=zip_err["refusal_category"])
        return zip_err
    assert zip_bytes is not None

    upload_id = new_upload_id()
    zip_filename = f"sandbox:{norm_path}.zip"
    extract_path_str = ""
    try:
        async with package_lock(tenant_id, sid):
            fresh = await get_package_meta(storage, tenant_id, sid) or {}
            if package_blocks_new_upload(fresh.get("status")) or package_rebuild_blocked(
                fresh.get("status"), force_rebuild=force_rebuild
            ):
                detail = _conflict_detail(fresh.get("status"), force_rebuild=force_rebuild)
                _log("conflict before save", project_id=project_id, server_id=sid)
                return _err("conflict", detail)
            try:
                await asyncio.to_thread(
                    extract_mcp_zip,
                    io.BytesIO(zip_bytes),
                    tenant_id=tenant_id,
                    upload_id=upload_id,
                    zip_filename=zip_filename,
                    declared_size=len(zip_bytes),
                )
            except McpZipError as exc:
                cleanup_prior_upload_extract(str(upload_extract_dir(tenant_id, upload_id)))
                _log(str(exc), project_id=project_id, refusal_category="validation")
                return _err("validation", str(exc))
            extract_path_str = str(upload_extract_dir(tenant_id, upload_id))
            old_extract = str(fresh.get("extract_path") or "").strip() or None
            saved = await save_package_doc_unless_build_in_flight(
                storage,
                tenant_id,
                sid,
                {
                    "record_type": "mcp_package",
                    "upload_id": upload_id,
                    "status": "uploaded",
                    "zip_filename": zip_filename,
                    "extract_path": extract_path_str,
                    "server_id": sid,
                    "dockerfile_candidates": [],
                    "build_log": "",
                },
                actor_id=owner_id,
            )
            if not saved:
                cleanup_prior_upload_extract(extract_path_str)
                held = await get_package_meta(storage, tenant_id, sid) or {}
                detail = detail_after_build_gate_refusal(
                    held,
                    build_in_progress_detail=_conflict_detail(
                        "building", force_rebuild=force_rebuild
                    ),
                )
                _log(
                    "conflict on save",
                    project_id=project_id,
                    server_id=sid,
                    refusal_category="conflict",
                )
                return _err("conflict", detail)
            if old_extract and old_extract != extract_path_str:
                cleanup_prior_upload_extract(old_extract)
    except Exception as exc:
        if extract_path_str:
            cleanup_prior_upload_extract(extract_path_str)
        _log(str(exc), project_id=project_id, refusal_category="pack_io")
        return _err("pack_io", str(exc)[:500])

    extract_path = Path(extract_path_str)
    candidates = await asyncio.to_thread(find_dockerfile_candidates, extract_path)
    cand_dicts = [c.to_dict() for c in candidates]
    async with package_lock(tenant_id, sid):
        analyzed = await update_package_meta_if_upload(
            storage,
            tenant_id,
            sid,
            upload_id,
            {"status": "analyzed", "dockerfile_candidates": cand_dicts, "server_id": sid},
            actor_id=owner_id,
        )
        if not analyzed:
            held = await get_package_meta(storage, tenant_id, sid) or {}
            detail = detail_after_build_gate_refusal(
                held,
                build_in_progress_detail=(
                    "A build or smoke test is already in progress for this package"
                ),
                expected_upload_id=upload_id,
            )
            _log(
                "analyze meta update refused",
                project_id=project_id,
                server_id=sid,
                upload_id=upload_id,
                refusal_category="conflict",
            )
            return _err("conflict", detail, upload_id=upload_id)

    df_rel = (dockerfile_relative_path or "").strip() or None
    if not df_rel:
        picked = pick_auto_dockerfile_candidate(cand_dicts)
        if not picked:
            issues = []
            for c in cand_dicts:
                issues.extend(c.get("preflight_issues") or [])
            _log("preflight blocked autofill", project_id=project_id, upload_id=upload_id)
            return _pipeline_result(
                "blocked",
                refusal_category="preflight",
                error="No single non-blocked Dockerfile candidate; pass dockerfile_relative_path or fix preflight",
                preflight_issues=issues,
                upload_id=upload_id,
                job_id=None,
                image_tag=None,
                discover_tool_count=None,
                log_tail="",
            )
        df_rel = str(picked.get("relative_path") or "")

    try:
        run_mode = normalize_zip_build_mode(mode)
        listen_port = validate_container_port_for_mode(run_mode, container_port)
        ep = normalize_endpoint_path(endpoint_path or "/mcp")
        assert_dockerfile_in_package(extract_path, df_rel, known_candidates=cand_dicts)
        assert_dockerfile_allowed_for_build(extract_path, df_rel)
    except HTTPException as exc:
        detail = _http_detail(exc)
        is_preflight = "blocked" in detail.lower() or "Dockerfile blocked" in detail
        if is_preflight:
            _log(detail, project_id=project_id, refusal_category="preflight")
            return _pipeline_result(
                "blocked",
                refusal_category="preflight",
                error=detail,
                preflight_issues=[{"message": detail}],
                upload_id=upload_id,
                job_id=None,
                image_tag=None,
                discover_tool_count=None,
                log_tail="",
            )
        _log(detail, project_id=project_id, refusal_category="validation")
        return _err("validation", detail, upload_id=upload_id)

    job_id = new_upload_id()[:12]
    image_tag = mcp_image_tag(tenant_id, sid, upload_id)

    # force_rebuild only gates pack-over-ready; after re-upload the row is analyzed, so claim as a new upload.
    # Cancel during Mongo claim must not leave status=building without a running ZIP job.
    async def _claim_and_spawn() -> tuple[bool, Optional[asyncio.Task]]:
        won = await claim_mcp_package_build_job(
            storage,
            tenant_id,
            sid,
            upload_id,
            {
                "status": "building",
                "job_id": job_id,
                "image_tag": image_tag,
                "selected_dockerfile": df_rel,
                "build_log": "",
                "error": None,
            },
            force_rebuild=False,
            actor_id=owner_id,
        )
        if not won:
            return False, None
        return True, asyncio.create_task(
            run_mcp_zip_build_job(
                storage=storage,
                tenant_id=tenant_id,
                server_id=sid,
                upload_id=upload_id,
                job_id=job_id,
                dockerfile_relative_path=df_rel,
                container_port=listen_port,
                mode=run_mode,
                endpoint_path=ep,
            )
        )

    phase = asyncio.create_task(_claim_and_spawn())
    try:
        claimed, job = await asyncio.shield(phase)
    except asyncio.CancelledError:
        claimed, job = await phase
        _log(
            "agent cancelled during claim/spawn; ZIP job continues if claimed",
            project_id=project_id,
            server_id=sid,
            job_id=job_id,
            refusal_category="cancelled",
        )
        raise

    if not claimed:
        held = await get_package_meta(storage, tenant_id, sid) or {}
        detail = detail_after_build_gate_refusal(
            held,
            build_in_progress_detail=(
                "A build or smoke test is already in progress for this package"
            ),
            expected_upload_id=upload_id,
        )
        _log("claim lost", project_id=project_id, server_id=sid, refusal_category="conflict")
        return _err("conflict", detail, upload_id=upload_id)
    assert job is not None

    try:
        await asyncio.shield(job)
    except asyncio.CancelledError:
        _log(
            "agent cancelled; ZIP job continues independently",
            project_id=project_id,
            server_id=sid,
            job_id=job_id,
            refusal_category="cancelled",
        )
        raise

    meta = await get_package_meta(storage, tenant_id, sid) or {}
    if str(meta.get("job_id") or "") != job_id:
        _log("superseded job", project_id=project_id, job_id=job_id, refusal_category="conflict")
        return _err("conflict", "Build job was superseded by another job", upload_id=upload_id)

    status = str(meta.get("status") or "build_failed")
    build_status = status if status in (_PIPELINE_OK | _PIPELINE_DOMAIN_FAIL) else "build_failed"
    _log("terminal", project_id=project_id, build_status=build_status, upload_id=upload_id, job_id=job_id)
    return _pipeline_result(
        build_status,
        error=meta.get("error"),
        log_tail=_log_tail(meta),
        image_tag=meta.get("image_tag") or image_tag,
        discover_tool_count=meta.get("discover_tool_count"),
        container_port=meta.get("container_port", listen_port),
        endpoint_path=ep,
        host_port=meta.get("host_port"),
        upload_id=upload_id,
        job_id=job_id,
    )
