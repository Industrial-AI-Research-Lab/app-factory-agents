import logging
from types import SimpleNamespace

from orchestration.map_node_contract import map_setting
from orchestration.map_node_item import agent_writes_context
from orchestration.map_node_run import MapRun
from orchestration.node_bindings import NodeBindingsUnavailable, node_bindings
from orchestration.validators import ValidatorRunner
from tools.value_references import ValueReferenceError

logger = logging.getLogger(__name__)


def _failed(node, reason, error):
    return {
        "status": "failed",
        "reason": reason,
        "error": error,
        "node_id": node["id"],
        "node_type": "map",
    }


def failure_for_log(result: dict) -> dict:
    """A failed map result carries every item answer; the log line keeps the
    counts and the first error instead."""
    if not isinstance(result.get("items"), list):
        return result
    failed = result.get("failed") or []
    errors = (failed[0].get("errors") or [None]) if failed else [None]
    summary = {
        key: value for key, value in result.items() if key not in ("items", "failed")
    }
    return {
        **summary,
        "item_count": len(result["items"]),
        "failed_count": len(failed),
        "first_error": errors[0],
    }


class MapNodeRunner:
    def __init__(self, orchestrator, phase_runner):
        self.orch = orchestrator
        self.phase_runner = phase_runner

    async def run(self, node, project_id, task_metadata, reject_feedback=None):
        project = self.orch.active_projects[project_id]
        marker = project.get("_resume_attempt")
        if isinstance(marker, dict) and marker.get("node_id") == node["id"]:
            project.pop("_resume_attempt")
            logger.info(
                "[MAP] project_id=%s node_id=%s task_id=%s — restart re-enters the node;"
                " completed items come from run progress",
                project_id,
                node["id"],
                marker.get("task_id"),
            )
        items = await ValidatorRunner._resolve(
            project["shared_context"], node["items_from"]
        )
        if not isinstance(items, list):
            logger.warning(
                "[MAP] project_id=%s node_id=%s items_from=%s type=%s — expected a list",
                project_id,
                node["id"],
                node["items_from"],
                type(items).__name__,
            )
            error = f"'{node['items_from']}' is not a list"
            return _failed(node, "map_items_not_a_list", error)
        agents = project.get("agents", self.orch.agent_pool)
        agent = await self.phase_runner.resolve_direct_agent(
            node["agent_type"], agents, project.get("tenant_id")
        )
        if agent is None:
            logger.warning(
                "[MAP] project_id=%s node_id=%s agent_type=%s — no such agent in the project",
                project_id,
                node["id"],
                node["agent_type"],
            )
            error = f"No agent found with type: {node['agent_type']}"
            return _failed(node, "map_agent_not_found", error)
        if agent_writes_context(node, agent):
            logger.warning(
                "[MAP] project_id=%s node_id=%s agent=%s can_delegate=%s — item agents"
                " may not write context or delegate",
                project_id,
                node["id"],
                getattr(agent, "agent_id", None),
                node.get("can_delegate") is True,
            )
            error = (
                f"Map node '{node['id']}': agent '{node['agent_type']}' can write"
                " shared context (context_write or can_delegate); items run in"
                " parallel, so only the node itself writes"
            )
            failure = _failed(node, "map_agent_writes_context", error)
            return {**failure, "code": "map_agent_writes_context"}
        if node.get("binding"):
            holder = SimpleNamespace(shared_context=project["shared_context"])
            try:
                bindings = node_bindings(node["id"])
            except NodeBindingsUnavailable as error:
                return _failed(node, "node_bindings_unavailable", str(error))
            try:
                items = await bindings.bound_map_items(holder, node["binding"], items)
            except ValueReferenceError as error:
                logger.warning(
                    "[MAP] project_id=%s node_id=%s binding=%s code=%s — items refused",
                    project_id,
                    node["id"],
                    node["binding"],
                    error.code,
                )
                return _failed(node, error.code, str(error))
        size = map_setting(node, "batch_size")
        batches = (
            items
            if size == 1
            else [items[i : i + size] for i in range(0, len(items), size)]
        )
        run = MapRun(self, node, project_id, project, agent, batches, task_metadata)
        return await run.execute(reject_feedback)
