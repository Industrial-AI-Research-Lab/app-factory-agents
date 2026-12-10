from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

from generation.schemas import (
    Catalog,
    CatalogAgent,
    Proposal,
    ProposalExistingAgent,
    ProposalNewAgent,
    ValidationIssue,
)
from llm.agent_model_params import ModelConfigResolutionError, resolve_model_config
from llm.model_config import ModelCapability
from orchestration.workflow_engine import WorkflowEngine
from schemas.configuration_schemas import AGENT_ID_PATTERN, AgentConfigurationCreate

logger = logging.getLogger(__name__)

_AGENT_ID_RE = re.compile(AGENT_ID_PATTERN)

ModelResolver = Callable[[str], Awaitable[Any]]


def _issue(code: str, path: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, path=path, message=message)


def _catalog_agent_names(catalog: Catalog) -> Set[str]:
    return {a.name for a in catalog.agents}


def _catalog_tool_names(catalog: Catalog) -> Set[str]:
    return {t.name for t in catalog.tools}


def _known_agent_keys(proposal: Proposal, catalog: Catalog) -> Set[str]:
    keys = set(_catalog_agent_names(catalog))
    for agent in proposal.agents:
        if isinstance(agent, ProposalNewAgent):
            keys.add(agent.key)
        elif isinstance(agent, ProposalExistingAgent):
            keys.add(agent.id)
    return keys


def _check_local_keys(proposal: Proposal, catalog: Catalog) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    catalog_names = _catalog_agent_names(catalog)
    seen: Set[str] = set()
    for index, agent in enumerate(proposal.agents):
        if not isinstance(agent, ProposalNewAgent):
            continue
        path = f"agents[{index}].key"
        if not _AGENT_ID_RE.fullmatch(agent.key):
            issues.append(_issue("invalid_local_key", path, f"Local Key {agent.key!r} is invalid"))
            continue
        if agent.key in catalog_names:
            issues.append(
                _issue(
                    "local_key_collides_with_catalog",
                    path,
                    f"Local Key {agent.key!r} collides with a Catalog Name",
                )
            )
        if agent.key in seen:
            issues.append(_issue("duplicate_local_key", path, f"Duplicate Local Key {agent.key!r}"))
        seen.add(agent.key)
    return issues


def _existing_agent_tools_outside_catalog(
    agent_name: str,
    agent_tools: List[str],
    allowed_tools: Set[str],
    path: str,
) -> List[ValidationIssue]:
    return [
        _issue(
            "existing_agent_tool_outside_catalog",
            path,
            f"Existing agent {agent_name!r} allows tool {tool!r} outside the selected Catalog subset",
        )
        for tool in agent_tools
        if tool not in allowed_tools
    ]


def _check_existing_refs(proposal: Proposal, catalog: Catalog) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    by_name = {a.name: a for a in catalog.agents}
    allowed_tools = _catalog_tool_names(catalog)
    for index, agent in enumerate(proposal.agents):
        if not isinstance(agent, ProposalExistingAgent):
            continue
        catalog_agent = by_name.get(agent.id)
        if catalog_agent is None:
            issues.append(
                _issue(
                    "unknown_existing_agent",
                    f"agents[{index}].id",
                    f"Existing agent {agent.id!r} is not in the Catalog",
                )
            )
            continue
        issues.extend(
            _existing_agent_tools_outside_catalog(
                catalog_agent.name,
                catalog_agent.tools,
                allowed_tools,
                f"agents[{index}].id",
            )
        )
    return issues


def _check_new_agent_tools(proposal: Proposal, catalog: Catalog) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    allowed = _catalog_tool_names(catalog)
    for index, agent in enumerate(proposal.agents):
        if not isinstance(agent, ProposalNewAgent):
            continue
        for field in ("allowed_tools", "allowed_mcp_tools"):
            values = getattr(agent.config, field) or []
            for tool in values:
                if tool not in allowed:
                    issues.append(
                        _issue(
                            "tool_outside_catalog",
                            f"agents[{index}].config.{field}",
                            f"Tool {tool!r} is outside the selected Catalog subset",
                        )
                    )
    return issues


def _check_new_agent_shape(proposal: Proposal) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    for index, agent in enumerate(proposal.agents):
        if not isinstance(agent, ProposalNewAgent):
            continue
        try:
            AgentConfigurationCreate(
                id=agent.key,
                type=agent.config.type,
                name=agent.config.name,
                system_prompt=agent.config.system_prompt,
                model=agent.config.model,
                allowed_tools=list(agent.config.allowed_tools),
                allowed_mcp_tools=list(agent.config.allowed_mcp_tools),
                allowed_delegation_targets=agent.config.allowed_delegation_targets,
                output_save_key=agent.config.output_save_key,
            )
        except Exception as exc:
            issues.append(
                _issue(
                    "invalid_new_agent_config",
                    f"agents[{index}].config",
                    str(exc),
                )
            )
    return issues


def _check_workflow_agents(proposal: Proposal, catalog: Catalog) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    known = _known_agent_keys(proposal, catalog)
    by_name = {a.name: a for a in catalog.agents}
    allowed_tools = _catalog_tool_names(catalog)
    for index, node in enumerate(proposal.workflow.nodes):
        path = f"workflow.nodes[{index}]"
        if node.agent_selection == "auction":
            issues.append(
                _issue(
                    "auction_not_allowed",
                    f"{path}.agent_selection",
                    "Proposal workflow nodes must use direct agent selection",
                )
            )
            continue
        if node.type != "phase":
            continue
        if node.agent_selection != "direct":
            issues.append(
                _issue(
                    "agent_selection_required",
                    f"{path}.agent_selection",
                    "Proposal phase nodes require agent_selection=direct",
                )
            )
            continue
        agent_type = str(node.agent_type or "").strip()
        if not agent_type:
            issues.append(
                _issue(
                    "missing_agent_type",
                    f"{path}.agent_type",
                    "direct selection requires agent_type (Name or Local Key)",
                )
            )
        elif agent_type not in known:
            issues.append(
                _issue(
                    "unknown_agent_ref",
                    f"{path}.agent_type",
                    f"agent_type {agent_type!r} is neither a Catalog Name nor a Local Key",
                )
            )
        else:
            catalog_agent = by_name.get(agent_type)
            if catalog_agent is not None:
                issues.extend(
                    _existing_agent_tools_outside_catalog(
                        catalog_agent.name,
                        catalog_agent.tools,
                        allowed_tools,
                        f"{path}.agent_type",
                    )
                )
                if bool(getattr(node, "can_delegate", False)):
                    issues.extend(
                        _existing_agent_delegation_tool_issues(
                            catalog_agent,
                            proposal,
                            catalog,
                            f"{path}.can_delegate",
                        )
                    )
    return issues


def _catalog_delegation_closure_issues(
    start_names: List[str],
    proposal: Proposal,
    catalog: Catalog,
    path: str,
) -> List[ValidationIssue]:
    """BFS over Catalog agents reachable via delegation_targets under can_delegate.

    Nested tasks inherit can_delegate; a peer with literal ``*`` or tools outside
    the Catalog subset is as unsafe as the same problem on the root.
    Existing Configurations are immutable — cannot freeze ``*`` the way
    ``_freeze_delegation_wildcards`` does for new agents.
    """
    known = _known_agent_keys(proposal, catalog)
    by_name = {a.name: a for a in catalog.agents}
    allowed_tools = _catalog_tool_names(catalog)
    issues: List[ValidationIssue] = []
    queue: List[str] = list(start_names)
    seen: Set[str] = set()
    while queue:
        name = queue.pop(0)
        if name in seen:
            continue
        seen.add(name)
        if name not in known:
            issues.append(
                _issue(
                    "delegation_target_outside_catalog",
                    path,
                    f"Delegation target {name!r} is outside Catalog Names and Local Keys",
                )
            )
            continue
        peer = by_name.get(name)
        if peer is None:
            continue
        issues.extend(
            _existing_agent_tools_outside_catalog(
                peer.name,
                peer.tools,
                allowed_tools,
                path,
            )
        )
        targets = list(peer.delegation_targets or [])
        if "*" in targets:
            issues.append(
                _issue(
                    "existing_agent_delegation_wildcard",
                    path,
                    f"Existing agent {peer.name!r} still lists literal '*' "
                    f"in allowed_delegation_targets; cannot prove tool-subset safety",
                )
            )
            continue
        for target in targets:
            if target not in seen:
                queue.append(target)
    return issues


def _existing_agent_delegation_tool_issues(
    catalog_agent: CatalogAgent,
    proposal: Proposal,
    catalog: Catalog,
    path: str,
) -> List[ValidationIssue]:
    targets = list(catalog_agent.delegation_targets or [])
    if not targets:
        return [
            _issue(
                "existing_agent_delegation_targets_unknown",
                path,
                f"Existing agent {catalog_agent.name!r} has can_delegate but no "
                f"Catalog delegation targets",
            )
        ]
    if "*" in targets:
        return [
            _issue(
                "existing_agent_delegation_wildcard",
                path,
                f"Existing agent {catalog_agent.name!r} still lists literal '*' "
                f"in allowed_delegation_targets; cannot prove tool-subset safety",
            )
        ]
    return _catalog_delegation_closure_issues(targets, proposal, catalog, path)


def _check_dag(proposal: Proposal) -> List[ValidationIssue]:
    workflow_def = {
        "nodes": [n.model_dump(exclude_none=True) for n in proposal.workflow.nodes],
        "edges": [
            e.model_dump(by_alias=True, exclude_none=True) for e in proposal.workflow.edges
        ],
    }
    try:
        WorkflowEngine.validate_dag(workflow_def)
    except ValueError as exc:
        return [_issue("invalid_dag", "workflow", str(exc))]
    return []


def _freeze_delegation_wildcards(proposal: Proposal, catalog: Catalog) -> None:
    """Replace runtime ``*`` with the Catalog/Local Key set that validation checks."""
    known = _known_agent_keys(proposal, catalog)
    for agent in proposal.agents:
        if not isinstance(agent, ProposalNewAgent):
            continue
        targets = list(agent.config.allowed_delegation_targets or [])
        if "*" not in targets:
            continue
        expanded = sorted(k for k in known if k != agent.key)
        frozen: List[str] = []
        seen: Set[str] = set()
        for target in targets:
            chunk = expanded if target == "*" else [target]
            for name in chunk:
                if name not in seen:
                    seen.add(name)
                    frozen.append(name)
        agent.config.allowed_delegation_targets = frozen


def _check_delegation(proposal: Proposal, catalog: Catalog) -> List[ValidationIssue]:
    known = _known_agent_keys(proposal, catalog)
    by_name = {a.name: a for a in catalog.agents}
    issues: List[ValidationIssue] = []
    graph: Dict[str, List[str]] = defaultdict(list)

    for index, agent in enumerate(proposal.agents):
        if not isinstance(agent, ProposalNewAgent):
            continue
        targets = agent.config.allowed_delegation_targets or []
        path = f"agents[{index}].config.allowed_delegation_targets"
        catalog_roots: List[str] = []
        for target in targets:
            if target not in known:
                issues.append(
                    _issue(
                        "delegation_target_outside_catalog",
                        path,
                        f"Delegation target {target!r} is outside Catalog Names and Local Keys",
                    )
                )
                continue
            graph[agent.key].append(target)
            if target in by_name:
                catalog_roots.append(target)
        if catalog_roots:
            issues.extend(
                _catalog_delegation_closure_issues(
                    catalog_roots, proposal, catalog, path
                )
            )

    visiting: Set[str] = set()
    visited: Set[str] = set()

    def visit(node: str, stack: List[str]) -> None:
        if node in visited:
            return
        if node in visiting:
            cycle = " -> ".join(stack[stack.index(node) :] + [node])
            issues.append(
                _issue(
                    "delegation_cycle",
                    "agents",
                    f"Delegation cycle detected: {cycle}",
                )
            )
            return
        visiting.add(node)
        for nxt in graph.get(node, []):
            visit(nxt, stack + [node])
        visiting.remove(node)
        visited.add(node)

    for start in list(graph):
        visit(start, [])
    return issues


async def _default_model_resolver(model_id: str, storage: Any = None) -> Any:
    return await resolve_model_config(
        model_id,
        storage=storage,
        require_known=True,
    )


async def _check_models(
    proposal: Proposal,
    *,
    storage: Any = None,
    resolve_model: Optional[ModelResolver] = None,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    resolver = resolve_model
    for index, agent in enumerate(proposal.agents):
        if not isinstance(agent, ProposalNewAgent):
            continue
        model = agent.config.model
        path = f"agents[{index}].config.model"
        try:
            if resolver is not None:
                config = await resolver(model)
            else:
                config = await _default_model_resolver(model, storage=storage)
        except ModelConfigResolutionError as exc:
            issues.append(_issue("model_unavailable", path, str(exc)))
            continue
        except Exception as exc:
            issues.append(_issue("model_unavailable", path, str(exc)))
            continue
        has_tools = bool(agent.config.allowed_tools or agent.config.allowed_mcp_tools)
        if has_tools and not config.supports(ModelCapability.TOOL_CALLING):
            issues.append(
                _issue(
                    "model_no_tool_calling",
                    path,
                    f"Model {model!r} does not support tool calling but tools are allowlisted",
                )
            )
    return issues


async def validate_proposal(
    proposal: Proposal,
    catalog: Catalog,
    *,
    storage: Any = None,
    resolve_model: Optional[ModelResolver] = None,
) -> List[ValidationIssue]:
    _freeze_delegation_wildcards(proposal, catalog)
    issues: List[ValidationIssue] = []
    issues.extend(_check_local_keys(proposal, catalog))
    issues.extend(_check_existing_refs(proposal, catalog))
    issues.extend(_check_new_agent_shape(proposal))
    issues.extend(_check_new_agent_tools(proposal, catalog))
    issues.extend(_check_workflow_agents(proposal, catalog))
    issues.extend(_check_dag(proposal))
    issues.extend(_check_delegation(proposal, catalog))
    issues.extend(await _check_models(proposal, storage=storage, resolve_model=resolve_model))
    if issues:
        logger.info(
            "[WF_GEN] validate generator=%s errors=%s",
            proposal.generator_id,
            len(issues),
        )
    return issues
