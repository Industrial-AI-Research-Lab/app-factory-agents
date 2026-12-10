from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, List, Optional, Sequence, Union

from config.configuration_resolution import (
    agent_wire_name_from_doc,
    dedupe_tenant_configs_by_wire_name,
)
from config.tool_configuration_schema import (
    drop_disabled_effective_docs,
    drop_system_docs_shadowed_by_owned,
    tool_doc_visible_for_tenant,
    tool_wire_name_from_doc,
)
from generation.errors import GenerationError
from generation.schemas import (
    Catalog,
    CatalogAgent,
    CatalogTool,
    GenerationRequest,
)
from tools.mcp_tool_ids import mcp_public_id_from_tool_ref, mcp_public_tool_id_from_doc

logger = logging.getLogger(__name__)

SYSTEM_TENANT_ID = "__system__"


def _agent_description(doc: dict[str, Any]) -> str:
    for key in ("short_description", "description", "long_description"):
        text = str(doc.get(key) or "").strip()
        if text:
            return text
    return ""


def _tool_name_aliases(
    docs: Sequence[Any],
) -> tuple[dict[str, str], dict[str, List[str]], set[str]]:
    catalog_names: set[str] = set()
    wire_to_names: dict[str, set[str]] = defaultdict(set)
    storage_ids: dict[str, str] = {}
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        catalog_name = _catalog_tool_name(doc)
        if not catalog_name:
            continue
        catalog_names.add(catalog_name)
        wire = tool_wire_name_from_doc(doc)
        if wire and wire != catalog_name:
            wire_to_names[wire].add(catalog_name)
        sid = str(doc.get("_id") or doc.get("tool_id") or "").strip()
        if sid and sid != catalog_name:
            storage_ids[sid] = catalog_name
    aliases: dict[str, str] = {}
    ambiguous: dict[str, List[str]] = {}
    for wire, names in wire_to_names.items():
        targets = set(names)
        if wire in catalog_names:
            targets.add(wire)
        ordered = sorted(targets)
        if len(ordered) == 1:
            aliases[wire] = ordered[0]
            continue
        ambiguous[wire] = ordered
        logger.warning(
            "[WF_GEN] ambiguous_mcp_wire wire=%r catalog_names=%s — expand on agent tools",
            wire,
            ordered,
        )
    for sid, name in storage_ids.items():
        if sid in ambiguous or sid in aliases:
            continue
        aliases[sid] = name
    return aliases, ambiguous, catalog_names


def _catalog_names_for_ref(
    ref: str,
    aliases: dict[str, str],
    ambiguous: dict[str, List[str]],
    catalog_names: set[str],
) -> List[str]:
    if ref in ambiguous:
        return list(ambiguous[ref])
    public = mcp_public_id_from_tool_ref(ref)
    if public in ambiguous:
        return list(ambiguous[public])
    if ref in aliases:
        return [aliases[ref]]
    if public in aliases:
        return [aliases[public]]
    if ref in catalog_names:
        return [ref]
    if public in catalog_names:
        return [public]
    return []


def _agent_delegation_targets(doc: dict[str, Any]) -> List[str]:
    names: List[str] = []
    seen: set[str] = set()
    for raw in doc.get("allowed_delegation_targets") or []:
        ref = str(raw or "").strip()
        if not ref or ref in seen:
            continue
        seen.add(ref)
        names.append(ref)
    return names


def _agent_tool_names(
    doc: dict[str, Any],
    aliases: dict[str, str],
    ambiguous: dict[str, List[str]],
    catalog_names: set[str],
    *,
    tenant_id: str,
    remap_docs: Sequence[Any],
) -> List[str]:
    from config.tool_configuration_schema import remap_legacy_builtin_allow_list

    names: List[str] = []
    seen: set[str] = set()
    for key in ("allowed_tools", "allowed_mcp_tools"):
        remapped = remap_legacy_builtin_allow_list(
            doc.get(key) or [],
            tenant_id=tenant_id,
            docs=remap_docs,
        )
        for ref in remapped:
            resolved = _catalog_names_for_ref(ref, aliases, ambiguous, catalog_names)
            if not resolved:
                logger.warning(
                    "[WF_GEN] unresolved_agent_tool_ref ref=%r — kept for subset check",
                    ref,
                )
                if ref not in seen:
                    seen.add(ref)
                    names.append(ref)
                continue
            for name in resolved:
                if name not in seen:
                    seen.add(name)
                    names.append(name)
    return names


def _filter_names(
    selector: Union[str, Sequence[str]],
    available: Sequence[str],
) -> List[str]:
    if selector == "all":
        return list(available)
    if isinstance(selector, list):
        if not selector:
            return []
        wanted = {str(x).strip() for x in selector if str(x).strip()}
        return [n for n in available if n in wanted]
    return list(available)


def _resolve_tool_selector(
    selector: Union[str, Sequence[str]],
    available: Sequence[str],
    aliases: dict[str, str],
    ambiguous: dict[str, List[str]],
    catalog_names: set[str],
) -> List[str]:
    if selector == "all":
        return list(available)
    if not isinstance(selector, list):
        return list(available)
    if not selector:
        return []
    available_set = set(available)
    resolved: List[str] = []
    seen: set[str] = set()
    unknown: List[str] = []
    for raw in selector:
        ref = str(raw or "").strip()
        if not ref:
            continue
        candidates = _catalog_names_for_ref(ref, aliases, ambiguous, catalog_names)
        if not candidates:
            unknown.append(ref)
            continue
        matched = False
        for name in candidates:
            if name not in available_set:
                continue
            matched = True
            if name not in seen:
                seen.add(name)
                resolved.append(name)
        if not matched:
            unknown.append(ref)
    if unknown:
        raise GenerationError(
            "unknown_tool_selector",
            f"request.tools entries are not in the Catalog: {unknown!r}",
        )
    return resolved


def _tool_input_schema(doc: dict[str, Any]) -> dict[str, Any]:
    for key in ("tool_schema", "schema", "parameters"):
        value = doc.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _tool_description(doc: dict[str, Any]) -> str:
    for key in ("short_description", "description", "long_description"):
        text = str(doc.get(key) or "").strip()
        if text:
            return text
    return ""


def _catalog_tool_name(doc: dict[str, Any]) -> str:
    if doc.get("source") == "mcp_server":
        return str(mcp_public_tool_id_from_doc(doc) or "").strip()
    return tool_wire_name_from_doc(doc)


class CatalogBuilder:
    def __init__(self, storage: Any):
        self._storage = storage

    async def build(self, tenant_id: str, request: GenerationRequest) -> Catalog:
        tenant = str(tenant_id or "").strip()
        if not tenant:
            logger.warning("[WF_GEN] catalog_builder tenant_id empty — returning empty catalog")
            return Catalog()

        tools, aliases, ambiguous, catalog_names, remap_docs = await self._build_tools(
            tenant, request.tools
        )
        agents = await self._build_agents(
            tenant,
            request.agents,
            aliases,
            ambiguous,
            catalog_names,
            remap_docs,
        )
        logger.info(
            "[WF_GEN] catalog tenant=%s agents=%s tools=%s",
            tenant,
            len(agents),
            len(tools),
        )
        return Catalog(agents=agents, tools=tools)

    async def _build_agents(
        self,
        tenant_id: str,
        selector: Union[str, Sequence[str]],
        aliases: dict[str, str],
        ambiguous: dict[str, List[str]],
        catalog_names: set[str],
        remap_docs: Sequence[Any],
    ) -> List[CatalogAgent]:
        docs = await self._storage.get_agent_configurations(
            enabled_only=True,
            tenant_id=tenant_id,
        )
        resolved = dedupe_tenant_configs_by_wire_name(
            [d for d in docs if isinstance(d, dict)],
            tenant_id,
            enabled_only=True,
        )
        by_name: dict[str, CatalogAgent] = {}
        for doc in resolved:
            name = agent_wire_name_from_doc(doc, runtime_tenant_id=tenant_id)
            if not name:
                continue
            by_name[name] = CatalogAgent(
                name=name,
                description=_agent_description(doc),
                tools=_agent_tool_names(
                    doc,
                    aliases,
                    ambiguous,
                    catalog_names,
                    tenant_id=tenant_id,
                    remap_docs=remap_docs,
                ),
                delegation_targets=_agent_delegation_targets(doc),
            )
        ordered = list(by_name.keys())
        selected = _filter_names(selector, ordered)
        return [by_name[n] for n in selected]

    async def _build_tools(
        self,
        tenant_id: str,
        selector: Union[str, Sequence[str]],
    ) -> tuple[
        List[CatalogTool],
        dict[str, str],
        dict[str, List[str]],
        set[str],
        List[dict[str, Any]],
    ]:
        builtin = await self._storage.get_tool_configurations(
            enabled_only=True,
            tenant_id=tenant_id,
        )
        # MCP must load unfiltered so a disabled tenant fork still shadows its
        # __system__ twin; drop disabled only after ranking (ADR-0013).
        mcp_raw = await self._storage.get_mcp_tool_configurations(
            enabled_only=False,
            tenant_id=tenant_id,
        )
        mcp = drop_disabled_effective_docs(
            drop_system_docs_shadowed_by_owned(mcp_raw or [])
        )
        remap_docs: List[dict[str, Any]] = [
            d for d in list(builtin or []) + list(mcp) if isinstance(d, dict)
        ]
        visible: List[dict[str, Any]] = []
        by_name: dict[str, CatalogTool] = {}
        for doc in remap_docs:
            if not tool_doc_visible_for_tenant(doc, tenant_id):
                continue
            if doc.get("enabled") is False:
                continue
            name = _catalog_tool_name(doc)
            if not name:
                continue
            owner = str(doc.get("tenant_id") or "").strip()
            existing = by_name.get(name)
            if existing is not None and owner != tenant_id:
                continue
            visible.append(doc)
            by_name[name] = CatalogTool(
                name=name,
                description=_tool_description(doc),
                input_schema=_tool_input_schema(doc),
            )
        aliases, ambiguous, catalog_names = _tool_name_aliases(visible)
        ordered = sorted(by_name.keys())
        selected = _resolve_tool_selector(
            selector, ordered, aliases, ambiguous, catalog_names
        )
        return (
            [by_name[n] for n in selected],
            aliases,
            ambiguous,
            catalog_names,
            remap_docs,
        )
