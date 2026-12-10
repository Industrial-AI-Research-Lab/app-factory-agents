from __future__ import annotations

import math
from typing import Any

# One shared manager runtime per (tenant, server) for tenant-scoped MCPs.
MCP_TENANT_SCOPE_PROJECT_ID = "__mcp_tenant_scope__"

_STARTUP_TIMEOUT_FLOOR_S = 30.0
_STARTUP_TIMEOUT_CAP_S = 300.0


def startup_timeout_seconds_from_runtime(runtime: dict[str, Any] | None) -> int:
    raw = (runtime or {}).get("timeout_seconds")
    try:
        timeout = float(raw) if raw is not None else _STARTUP_TIMEOUT_FLOOR_S
    except (TypeError, ValueError):
        timeout = _STARTUP_TIMEOUT_FLOOR_S
    if math.isnan(timeout):
        timeout = _STARTUP_TIMEOUT_FLOOR_S
    return int(max(_STARTUP_TIMEOUT_FLOOR_S, min(_STARTUP_TIMEOUT_CAP_S, timeout)))


def _external_mcp_runtime_from_tool_doc(tool_doc: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(tool_doc, dict):
        return {}
    metadata = tool_doc.get("metadata") if isinstance(tool_doc.get("metadata"), dict) else {}
    runtime = metadata.get("external_mcp") if isinstance(metadata.get("external_mcp"), dict) else {}
    return runtime


def startup_timeout_seconds_across_tool_docs(tool_docs: list[Any] | None) -> int:
    docs = [doc for doc in (tool_docs or []) if isinstance(doc, dict)]
    if not docs:
        return startup_timeout_seconds_from_runtime(None)
    return max(
        startup_timeout_seconds_from_runtime(_external_mcp_runtime_from_tool_doc(doc))
        for doc in docs
    )


async def load_startup_timeout_sibling_docs(
    storage: Any,
    tenant_id: str,
    server_id: str,
) -> list[dict[str, Any]]:
    from storage.tool_doc_storage import get_mcp_tool_configurations
    from tools.mcp_tool_ids import (
        _tenant_matches,
        tenant_ids_for_storage_lookup,
    )

    if not server_id:
        return []
    lookup_ids = tenant_ids_for_storage_lookup(tenant_id)
    owner_ids = (*lookup_ids, "__system__", None)
    raw_docs = await get_mcp_tool_configurations(
        storage,
        enabled_only=False,
        tenant_ids=owner_ids,
        mcp_server=server_id,
    )
    by_id: dict[str, dict[str, Any]] = {}
    for doc in raw_docs or []:
        if not isinstance(doc, dict):
            continue
        doc_id = str(doc.get("_id") or "").strip()
        if doc_id:
            by_id[doc_id] = doc
        else:
            by_id[f"anon:{len(by_id)}"] = doc
    matched = [
        doc
        for doc in by_id.values()
        if doc.get("source") == "mcp_server"
        and str(doc.get("mcp_server") or "").strip() == server_id
        and _tenant_matches(doc, tenant_id)
    ]
    tenant_names = {
        str(doc.get("name") or "").strip()
        for doc in matched
        if str(doc.get("tenant_id") or "") != "__system__"
        and str(doc.get("name") or "").strip()
    }
    return [
        doc
        for doc in matched
        if not (
            str(doc.get("tenant_id") or "") == "__system__"
            and str(doc.get("name") or "").strip() in tenant_names
        )
    ]
