"""Shared MCP ZIP build job, smoke discover, and per-server locks.

HTTP routes and the sandbox-build builtin both call these helpers so the
status machine stays one implementation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from schemas.configuration_schemas import MCPServerDiscoverRequest
from tools.mcp_image_build_service import append_build_log, docker_build_mcp_image, mcp_image_tag
from tools.mcp_package_storage import (
    get_package_meta,
    save_built_image_doc,
    update_package_meta_if_job,
)
from tools.mcp_tool_ids import validate_mcp_segment_id
from tools.mcp_wizard_cleanup import flush_pending_server_wizard_cleanup
from tools.mcp_zip_build_policy import (
    _ZIP_SMOKE_SEGMENT,
    normalize_zip_build_mode,
    resolve_listen_port_explicit,
)

logger = logging.getLogger(__name__)

# In-process lock avoids duplicate claim attempts per worker; cross-worker uses Mongo claim.
_BUILD_LOCKS: dict[str, asyncio.Lock] = {}


def package_lock(tenant_id: str, server_id: str) -> asyncio.Lock:
    """Serialize upload/build start per MCP server, not whole tenant."""
    key = f"{tenant_id}:{server_id}"
    lk = _BUILD_LOCKS.get(key)
    if lk is None:
        lk = asyncio.Lock()
        _BUILD_LOCKS[key] = lk
    return lk


def zip_smoke_server_id(server_id: str, upload_id: str) -> str:
    """Ephemeral server_id for smoke so host ports do not collide with live MCP configs."""
    suffix = re.sub(r"[^a-zA-Z0-9]+", "", str(upload_id or ""))[:8] or "0"
    return validate_mcp_segment_id(f"{server_id}{_ZIP_SMOKE_SEGMENT}{suffix}", "server_id")


def zip_smoke_timeout_seconds() -> float:
    raw = os.environ.get("MCP_ZIP_SMOKE_TIMEOUT_SECONDS", "120").strip()
    try:
        return max(30.0, min(300.0, float(raw)))
    except (TypeError, ValueError):
        return 120.0


async def mark_zip_package_job_failed(
    *,
    storage,
    tenant_id: str,
    server_id: str,
    upload_id: str,
    job_id: str,
    terminal_status: str,
    error_msg: str,
    log: str,
    image_tag: str,
    container_port: int,
    update_built_image: bool = False,
) -> None:
    current = await get_package_meta(storage, tenant_id, server_id) or {}
    if str(current.get("job_id") or "") != job_id:
        return
    err = str(error_msg or "build job failed")[:500]
    phase = "done" if terminal_status == "smoke_failed" else "build"
    if update_built_image:
        try:
            await save_built_image_doc(
                storage,
                tenant_id,
                server_id,
                upload_id,
                {
                    "record_type": "mcp_built_image",
                    "upload_id": upload_id,
                    "image_tag": image_tag,
                    "status": terminal_status,
                    "build_log": log,
                    "discover_tool_count": 0,
                    "container_port": container_port,
                    "error": err,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        except Exception as img_exc:
            logger.warning(
                "[MCP_BUILD] tenant=%s server=%s upload=%s — built image doc update failed: %s",
                tenant_id,
                server_id,
                upload_id,
                img_exc,
            )
    updated = await update_package_meta_if_job(
        storage,
        tenant_id,
        server_id,
        job_id,
        {
            "status": terminal_status,
            "phase": phase,
            "build_log": log,
            "error": err,
        },
    )
    if updated:
        await flush_pending_server_wizard_cleanup(
            storage,
            tenant_id=tenant_id,
            server_id=server_id,
            terminal_status=terminal_status,
            trigger=terminal_status,
        )


async def smoke_discover_mcp_image(
    *,
    storage,
    tenant_id: str,
    server_id: str,
    image_tag: str,
    mode: str,
    container_port: int,
    endpoint_path: str = "/mcp",
    on_progress=None,
    runtime_out: dict | None = None,
) -> list:
    # Lazy: avoid module-level tools → api.routes cycle (tool_configurations imports mcp_packages).
    from api.routes.tool_configurations import _execute_mcp_discovery_once

    run_mode = normalize_zip_build_mode(mode)
    timeout_s = zip_smoke_timeout_seconds()
    discover_kwargs: dict = {
        "server_id": server_id,
        "endpoint": "",
        "mode": run_mode,
        "timeout_seconds": timeout_s,
        "image": image_tag,
    }
    if run_mode == "streamable-http":
        discover_kwargs["container_port"] = container_port
        discover_kwargs["endpoint_path"] = endpoint_path or "/mcp"
    body = MCPServerDiscoverRequest(**discover_kwargs)
    port_log = container_port if run_mode == "streamable-http" else "stdio"
    logger.info(
        "[MCP_SMOKE] tenant=%s server=%s image=%s mode=%s port=%s timeout_s=%s — discover start",
        tenant_id,
        server_id,
        image_tag,
        run_mode,
        port_log,
        timeout_s,
    )
    delays = (2.0, 4.0, 8.0, 12.0)
    attempts = 5
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        if on_progress and attempt == 0:
            await on_progress("[smoke] starting container and MCP session…\n")
        if attempt > 0 and on_progress:
            wait_s = delays[min(attempt - 1, len(delays) - 1)]
            err = last_exc
            detail = ""
            if err is not None:
                detail = str(err).replace("\n", " ").strip()[:160]
            kind = type(err).__name__ if err else "error"
            hint = f"{kind}: {detail}" if detail else kind
            await on_progress(
                f"[smoke] retry {attempt + 1}/{attempts} in {wait_s:.0f}s ({hint})…\n"
            )
            await asyncio.sleep(wait_s)
        elif attempt > 0:
            await asyncio.sleep(delays[min(attempt - 1, len(delays) - 1)])
        try:
            return await _execute_mcp_discovery_once(
                body,
                tenant=tenant_id,
                storage=storage,
                runtime_out=runtime_out,
            )
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "[MCP_SMOKE] tenant=%s server=%s attempt=%d/%d failed: %s",
                tenant_id,
                server_id,
                attempt + 1,
                attempts,
                exc,
            )
    assert last_exc is not None
    raise last_exc


async def run_mcp_zip_build_job(
    *,
    storage,
    tenant_id: str,
    server_id: str,
    upload_id: str,
    job_id: str,
    dockerfile_relative_path: str,
    container_port: int,
    mode: str,
    endpoint_path: str,
) -> None:
    """Persists status in Mongo; callers must re-read package meta for the terminal result."""
    pkg = await get_package_meta(storage, tenant_id, server_id) or {}
    if pkg.get("job_id") != job_id:
        return
    extract_path = Path(str(pkg.get("extract_path") or ""))
    log = str(pkg.get("build_log") or "")
    image_tag = str(pkg.get("image_tag") or mcp_image_tag(tenant_id, server_id, upload_id))

    async def _job_still_active() -> bool:
        current = await get_package_meta(storage, tenant_id, server_id) or {}
        return str(current.get("job_id") or "") == job_id

    async def _patch(fields: dict) -> bool:
        nonlocal log
        patch_fields = dict(fields)
        if "build_log" in patch_fields:
            log = patch_fields["build_log"]
        else:
            patch_fields["build_log"] = log
        ok = await update_package_meta_if_job(
            storage,
            tenant_id,
            server_id,
            job_id,
            patch_fields,
        )
        if not ok:
            logger.warning(
                "[MCP_BUILD] tenant=%s server=%s upload=%s job=%s — superseded, skip patch",
                tenant_id,
                server_id,
                upload_id,
                job_id,
            )
        elif patch_fields.get("status") in {"ready", "build_failed", "smoke_failed"}:
            await flush_pending_server_wizard_cleanup(
                storage,
                tenant_id=tenant_id,
                server_id=server_id,
                terminal_status=str(patch_fields["status"]),
                trigger=str(patch_fields["status"]),
            )
        return ok

    smoke_budget = zip_smoke_timeout_seconds() * 6
    smoke_sid = ""
    listen_port = int(container_port)
    in_smoke_phase = False
    try:
        if not await _patch({"phase": "build", "status": "building"}):
            return
        build_res = await docker_build_mcp_image(
            tenant_id=tenant_id,
            server_id=server_id,
            upload_id=upload_id,
            extract_root=extract_path,
            dockerfile_relative_path=dockerfile_relative_path,
        )
        log = append_build_log(log, build_res.get("stdout") or "", build_res.get("stderr") or "")
        if not await _job_still_active():
            return
        if int(build_res.get("exit_code", 1)) != 0:
            await _patch(
                {
                    "status": "build_failed",
                    "phase": "build",
                    "build_log": log,
                    "error": "docker build failed",
                }
            )
            return

        run_mode = normalize_zip_build_mode(mode)
        listen_port = resolve_listen_port_explicit(run_mode, int(container_port))
        log = append_build_log(
            log,
            f"\n[smoke] Docker build finished (image_ready). Image: {image_tag}\n",
            "",
        )
        if not await _job_still_active():
            return
        await save_built_image_doc(
            storage,
            tenant_id,
            server_id,
            upload_id,
            {
                "record_type": "mcp_built_image",
                "upload_id": upload_id,
                "image_tag": image_tag,
                "status": "image_ready",
                "build_log": log,
                "discover_tool_count": 0,
                "container_port": listen_port,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        if not await _patch(
            {
                "status": "image_ready",
                "phase": "smoke",
                "build_log": log,
                "container_port": listen_port,
                "error": None,
            }
        ):
            return
        smoke_sid = zip_smoke_server_id(server_id, upload_id)
        in_smoke_phase = True

        async def _smoke_log(line: str) -> None:
            nonlocal log
            if not await _job_still_active():
                return
            log = append_build_log(log, line, "")
            await _patch(
                {
                    "phase": "smoke",
                    "status": "smoke_running",
                    "build_log": log,
                    "container_port": listen_port,
                }
            )

        port_hint = (
            f"container_port={listen_port}"
            if run_mode == "streamable-http"
            else "stdio (no host port)"
        )
        log = append_build_log(
            log,
            f"\n[smoke] Docker build finished. Starting MCP discover "
            f"(mode={run_mode}, {port_hint}, probe_id={smoke_sid})…\n",
            "",
        )
        if not await _patch(
            {
                "phase": "smoke",
                "status": "smoke_running",
                "build_log": log,
                "container_port": listen_port,
            }
        ):
            return
        runtime_out: dict = {}
        discovered = await asyncio.wait_for(
            smoke_discover_mcp_image(
                storage=storage,
                tenant_id=tenant_id,
                server_id=smoke_sid,
                image_tag=image_tag,
                mode=run_mode,
                container_port=listen_port,
                endpoint_path=endpoint_path,
                on_progress=_smoke_log,
                runtime_out=runtime_out,
            ),
            timeout=smoke_budget,
        )
        if not await _job_still_active():
            return
        log = append_build_log(
            log,
            f"\n[smoke] Discover OK — {len(discovered)} tool(s).\n",
            "",
        )
        if not await _job_still_active():
            return
        host_port = runtime_out.get("host_port")
        ready_patch: dict = {
            "status": "ready",
            "phase": "done",
            "build_log": log,
            "discover_tool_count": len(discovered),
            "container_port": listen_port,
            "error": None,
        }
        if isinstance(host_port, int) and host_port > 0:
            ready_patch["host_port"] = host_port
        await save_built_image_doc(
            storage,
            tenant_id,
            server_id,
            upload_id,
            {
                "record_type": "mcp_built_image",
                "upload_id": upload_id,
                "image_tag": image_tag,
                "status": "ready",
                "build_log": log,
                "discover_tool_count": len(discovered),
                "container_port": listen_port,
                **({"host_port": host_port} if isinstance(host_port, int) and host_port > 0 else {}),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        if not await _patch(ready_patch):
            return
        logger.info(
            "[MCP_SMOKE] tenant=%s server=%s upload=%s tools=%d — ready",
            tenant_id,
            server_id,
            upload_id,
            len(discovered),
        )
    except asyncio.TimeoutError:
        logger.error(
            "[MCP_BUILD] tenant=%s server=%s upload=%s job=%s smoke_sid=%s image=%s — smoke timed out",
            tenant_id,
            server_id,
            upload_id,
            job_id,
            smoke_sid,
            image_tag,
        )
        log = append_build_log(
            log,
            "",
            f"\n[smoke] Timed out after {int(smoke_budget)}s. "
            "Check API logs [MCP_SMOKE] / [EXTERNAL_MCP] or retry.\n",
        )
        await mark_zip_package_job_failed(
            storage=storage,
            tenant_id=tenant_id,
            server_id=server_id,
            upload_id=upload_id,
            job_id=job_id,
            terminal_status="smoke_failed",
            error_msg=f"Smoke discover timed out after {int(smoke_budget)}s",
            log=log,
            image_tag=image_tag,
            container_port=listen_port,
            update_built_image=True,
        )
    except Exception as exc:
        logger.error(
            "[MCP_BUILD] tenant=%s server=%s upload=%s job=%s failed: %s",
            tenant_id,
            server_id,
            upload_id,
            job_id,
            exc,
            exc_info=True,
        )
        log = append_build_log(log, "", f"\n[smoke] Failed: {exc}\n")
        if in_smoke_phase:
            await mark_zip_package_job_failed(
                storage=storage,
                tenant_id=tenant_id,
                server_id=server_id,
                upload_id=upload_id,
                job_id=job_id,
                terminal_status="smoke_failed",
                error_msg=str(exc),
                log=log,
                image_tag=image_tag,
                container_port=listen_port,
                update_built_image=True,
            )
        else:
            await mark_zip_package_job_failed(
                storage=storage,
                tenant_id=tenant_id,
                server_id=server_id,
                upload_id=upload_id,
                job_id=job_id,
                terminal_status="build_failed",
                error_msg=str(exc),
                log=log,
                image_tag=image_tag,
                container_port=listen_port,
                update_built_image=False,
            )
