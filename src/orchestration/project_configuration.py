"""Resolve the workflow and agents a project runs: its own configuration, or the library."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from agents.generic_agent import GenericAgent
from orchestration.project_workflow import WorkflowUnavailableError, resolve_project_workflow

logger = logging.getLogger(__name__)


class ProjectConfigurationMissingError(WorkflowUnavailableError):
    """A WorkflowUnavailableError, so every handler that fails a project on a deleted
    workflow fails it when the configuration is missing or belongs to another
    project."""

def referenced_configuration_id(project: dict | None) -> str:
    if not isinstance(project, dict):
        return ""
    return str(project.get("configuration_id") or "").strip()


def log_configuration_source(project_id: str | None, source: str) -> None:
    logger.info(
        "[ENGINE] project_id=%s source=%s — configuration source selected",
        project_id or "",
        source,
    )


def workflow_display_name(workflow: dict) -> str | None:
    for key in ("display_name", "name"):
        text = str(workflow.get(key) or "").strip()
        if text:
            return text
    if workflow.get("_id") is None:
        return None
    text = str(workflow["_id"]).strip()
    return text or None


async def library_editor_target(storage, workflow: dict, tenant_id: str) -> dict | None:
    snapshot_id = workflow.get("_id") if isinstance(workflow, dict) else None
    if snapshot_id is None:
        return None
    try:
        library = await resolve_project_workflow(
            storage, str(snapshot_id), str(tenant_id or "")
        )
    except Exception:
        logger.warning(
            "[ENGINE] tenant_id=%s workflow_id=%s — library lookup for the editor link failed",
            tenant_id,
            snapshot_id,
        )
        return None
    if not isinstance(library, dict) or library.get("_id") is None:
        return None
    # Tenant resolution can answer with another copy of the same name.
    if str(library["_id"]) != str(snapshot_id):
        return None
    return {"id": str(library["_id"]), "tenant_id": library.get("tenant_id")}


async def read_project_configuration(storage, configuration_id: str) -> dict | None:
    getter = getattr(storage, "get_project_configuration", None)
    if getter is None:
        return None
    return await getter(configuration_id)


async def require_project_configuration(storage, project: dict | None) -> dict:
    configuration_id = referenced_configuration_id(project)
    project_id = str((project or {}).get("project_id") or "")
    tenant_id = str((project or {}).get("tenant_id") or "").strip()
    document = await read_project_configuration(storage, configuration_id)
    if not isinstance(document, dict):
        raise ProjectConfigurationMissingError(
            f"Project '{project_id}' references configuration '{configuration_id}' which is not stored"
        )
    stored_project_id = str(document.get("project_id") or "")
    stored_tenant_id = str(document.get("tenant_id") or "").strip()
    if stored_project_id != project_id or stored_tenant_id != tenant_id:
        raise ProjectConfigurationMissingError(
            f"Configuration '{configuration_id}' does not belong to project '{project_id}'"
        )
    return document


def agent_configs_for_runtime(document: dict) -> list[dict]:
    configs: list[dict] = []
    for raw in document.get("agents") or []:
        if not isinstance(raw, dict):
            continue
        cfg = dict(raw)
        agent_id = str(cfg.get("agent_id") or "").strip()
        cfg.setdefault("name", agent_id)
        cfg.setdefault("_id", agent_id)
        cfg.setdefault("type", "worker")
        configs.append(cfg)
    return configs


def build_agents_from_project_configuration(document: dict, deps: dict[str, Any]) -> list:
    agents = []
    for cfg in agent_configs_for_runtime(document):
        agent = GenericAgent(cfg)
        agent.inject_dependencies(
            shared_context=None,
            tool_registry=deps.get("tool_registry"),
            llm_client=deps.get("llm_client"),
            event_emitter=deps.get("event_emitter"),
            mcp_executor=deps.get("mcp_executor"),
        )
        agents.append(agent)
    return agents


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def public_agent(agent) -> dict:
    cfg = dict(getattr(agent, "config", {}) or {})
    agent_id = str(cfg.get("agent_id") or getattr(agent, "agent_id", "") or "").split("@", 1)[0]
    cfg["agent_id"] = agent_id
    if cfg.get("origin") not in ("project", "library"):
        cfg["origin"] = "library"
    return cfg


async def execution_configuration(orchestrator, project: dict) -> dict:
    """Persists nothing. A restored library run caches its checkpoint binding
    on the given project dict."""
    workflow = await orchestrator._load_workflow_definition(project)
    agents = await orchestrator.projects._resolve_agent_pool_for_project(
        orchestrator.agent_pool,
        project.get("tenant_id"),
        project=project,
    )
    source = "project" if referenced_configuration_id(project) else "library"
    generator_id = None
    created_at = None
    if source == "project":
        document = await require_project_configuration(orchestrator.storage, project)
        generator_id = document.get("generator_id")
        created_at = _iso(document.get("created_at"))
    return {
        "source": source,
        "workflow": workflow,
        "agents": [public_agent(agent) for agent in agents],
        "generator_id": generator_id,
        "created_at": created_at,
    }
