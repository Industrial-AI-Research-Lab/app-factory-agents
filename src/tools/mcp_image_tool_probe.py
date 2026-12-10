from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from api.deps import get_external_mcp_manager
from schemas.tenant_schemas import resolve_mcp_call_timeout_ceiling
from tools.external_mcp import MCPCallTimeoutError
from tools.mcp_image_tool_probe_support import (
    DENIED_ACTION,
    STARTUP_TIMEOUT,
    classify_probe_failure,
    clamp_timeout,
    error_text,
    failure_payload,
    image_digest_changed,
    normalize_endpoint_path,
    normalize_port,
    normalize_probe_mode,
    probe_error,
    probe_ok,
    probe_runtime_server_id,
    refusal,
    runtime_mismatch,
    tool_declares_read_only,
    tool_names,
    truncate_value,
)
from tools.mcp_sandbox_package_build import _owner_gate
from tools.mcp_tool_ids import McpSegmentIdError
from tools.mcp_zip_service import normalize_zip_import_server_id

logger = logging.getLogger(__name__)


def _log(msg: str, **keys: Any) -> None:
    parts = " ".join(f"{k}={v}" for k, v in keys.items() if v is not None)
    logger.warning("[MCP_PROBE] %s — %s", parts, msg) if keys else logger.warning(
        "[MCP_PROBE] — %s", msg
    )


def _peek_runtime(manager, project_id: str, tenant_id: str, server_id: str):
    key = manager._key(project_id, tenant_id, server_id)
    return manager._servers.get(key)


@asynccontextmanager
async def _probe_session(manager, *, project_id: str, tenant_id: str, server_id: str) -> AsyncIterator[None]:
    session = getattr(manager, "probe_session", None)
    if callable(session):
        async with session(project_id=project_id, tenant_id=tenant_id, server_id=server_id):
            yield
        return
    yield


async def probe_mcp_tool_on_built_image(
    *,
    storage,
    project_id: str,
    image_tag: str,
    server_id: str,
    mode: str,
    tool_name: str,
    arguments: Optional[dict] = None,
    container_port: Optional[int] = None,
    endpoint_path: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
    manager=None,
) -> dict:
    gate_err, _owner_id, tenant_id = await _owner_gate(
        storage, project_id, denied_action=DENIED_ACTION
    )
    if gate_err:
        return gate_err
    assert tenant_id is not None

    image = str(image_tag or "").strip()
    tool = str(tool_name or "").strip()
    if not image:
        _log("empty image_tag", project_id=project_id, refusal_category="validation")
        return refusal("validation", "image_tag is required")
    if not tool:
        _log("empty tool_name", project_id=project_id, refusal_category="validation")
        return refusal("validation", "tool_name is required")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return refusal("validation", "arguments must be an object")
    if not str(server_id or "").strip():
        return refusal("validation", "server_id is required")
    try:
        package_sid = normalize_zip_import_server_id(server_id)
    except McpSegmentIdError as exc:
        return refusal("validation", str(exc))

    run_mode, mode_err = normalize_probe_mode(mode)
    if mode_err:
        return mode_err
    assert run_mode is not None
    port, port_err = normalize_port(container_port)
    if port_err:
        return port_err
    assert port is not None
    path, path_err = normalize_endpoint_path(endpoint_path)
    if path_err:
        return path_err
    assert path is not None

    settings = None
    getter = getattr(storage, "get_tenant_settings", None)
    if callable(getter):
        settings = await getter(tenant_id)
    ceiling = resolve_mcp_call_timeout_ceiling(settings if isinstance(settings, dict) else None)
    call_timeout, timeout_err = clamp_timeout(timeout_seconds, ceiling)
    if timeout_err:
        return timeout_err
    assert call_timeout is not None

    runtime_sid = probe_runtime_server_id(package_sid)
    base_fields = {
        "image_tag": image,
        "server_id": package_sid,
        "runtime_server_id": runtime_sid,
        "tool_name": tool,
        "mode": run_mode,
    }

    mgr = manager if manager is not None else get_external_mcp_manager()
    if mgr is None:
        _log("manager missing", project_id=project_id, refusal_category="manager_unavailable")
        return refusal(
            "manager_unavailable",
            "External MCP manager is not available",
            **base_fields,
        )

    async with _probe_session(
        mgr, project_id=project_id, tenant_id=tenant_id, server_id=runtime_sid
    ):
        existing = _peek_runtime(mgr, project_id, tenant_id, runtime_sid)
        needs_recreate = False
        if existing is not None:
            if getattr(existing, "durable", False):
                _log(
                    "durable catalog runtime blocks probe",
                    project_id=project_id,
                    server_id=runtime_sid,
                    image=image,
                )
                return refusal(
                    "image_unavailable",
                    "Probe runtime id collides with a durable catalog MCP container; "
                    "refusing to replace it",
                    **base_fields,
                )
            needs_recreate = runtime_mismatch(
                existing, image=image, mode=run_mode, port=port, endpoint_path=path
            ) or await image_digest_changed(mgr, existing, image)
        if needs_recreate:
            _log(
                "runtime mismatch recreate",
                project_id=project_id,
                server_id=runtime_sid,
                image=image,
            )
            await mgr.stop_server(
                project_id=project_id,
                tenant_id=tenant_id,
                server_id=runtime_sid,
                stop_reason="config",
                lock_held=True,
            )

        try:
            await mgr.ensure_server(
                project_id=project_id,
                server_id=runtime_sid,
                tenant_id=tenant_id,
                image=image,
                container_port=port,
                endpoint_path=path,
                startup_timeout_seconds=STARTUP_TIMEOUT,
                mode=run_mode,
                lock_held=True,
            )
        except Exception as exc:
            _log(
                "ensure failed",
                project_id=project_id,
                server_id=runtime_sid,
                refusal_category="image_unavailable",
            )
            return refusal(
                "image_unavailable",
                f"Failed to start MCP image for probe: {exc}",
                **base_fields,
            )

        runtime = _peek_runtime(mgr, project_id, tenant_id, runtime_sid)
        if runtime is not None and (
            runtime_mismatch(
                runtime, image=image, mode=run_mode, port=port, endpoint_path=path
            )
            or await image_digest_changed(mgr, runtime, image)
        ):
            return refusal(
                "image_unavailable",
                "MCP probe runtime changed before the tool call completed",
                **base_fields,
            )
        container_name = getattr(runtime, "container_name", None) if runtime else None
        base_fields["container_name"] = container_name

        try:
            tools = await mgr.discover_tools(
                project_id=project_id,
                tenant_id=tenant_id,
                server_id=runtime_sid,
            )
        except Exception as exc:
            _log("discover failed", project_id=project_id, server_id=runtime_sid)
            return refusal(
                "image_unavailable",
                f"Failed to list tools on MCP image: {exc}",
                **base_fields,
            )

        if tool not in tool_names(tools):
            _log(
                "tool not found",
                project_id=project_id,
                tool=tool,
                error_class="tool_not_found",
            )
            return probe_error(
                "tool_not_found",
                f"Tool '{tool}' was not found on the MCP image",
                **base_fields,
            )

        read_only = tool_declares_read_only(tools, tool)
        unknown_outcome = {"outcome_unknown": True} if not read_only else {}

        try:
            raw = await mgr.call_tool(
                project_id=project_id,
                tenant_id=tenant_id,
                server_id=runtime_sid,
                tool_name=tool,
                arguments=arguments,
                timeout_seconds=call_timeout,
            )
        except MCPCallTimeoutError as exc:
            msg, truncated = truncate_value(str(exc) or "MCP tool call timed out")
            _log("timeout", project_id=project_id, tool=tool, error_class="timeout")
            return probe_error(
                "timeout",
                str(msg),
                truncated=truncated,
                **base_fields,
                **unknown_outcome,
            )
        except Exception as exc:
            msg, truncated = truncate_value(str(exc))
            error_class, env_name = classify_probe_failure(str(exc))
            _log("call exception", project_id=project_id, tool=tool, error_class=error_class)
            return probe_error(
                error_class,
                str(msg),
                truncated=truncated,
                env_name=env_name,
                **base_fields,
                **unknown_outcome,
            )

        failed = failure_payload(raw)
        if failed is not None:
            error_class, env_name = classify_probe_failure(failed)
            msg, truncated = truncate_value(error_text(failed) or "MCP tool returned an error")
            _log("call error", project_id=project_id, tool=tool, error_class=error_class)
            return probe_error(
                error_class,
                str(msg),
                truncated=truncated,
                env_name=env_name,
                **base_fields,
            )

        result, truncated = truncate_value(raw)
        _log("probe ok", project_id=project_id, tool=tool, truncated=truncated)
        return probe_ok(result, truncated=truncated, **base_fields)

