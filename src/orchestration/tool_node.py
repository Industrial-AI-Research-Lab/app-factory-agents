import logging
import uuid

from orchestration.node_bindings import NodeBindingsUnavailable, node_bindings
from orchestration.tool_node_agent import (
    ToolNodeAgent,
    ToolNodeCancelled,
    ToolNodeFailure,
    ToolNodeSkipped,
)
from schemas import EventSchema, TaskSchema
from tools.value_references import ValueReferenceError

logger = logging.getLogger(__name__)


class ToolNodeRunner:
    def __init__(self, orchestrator):
        self.orch = orchestrator

    async def run(self, node, project_id):
        project = self.orch.active_projects[project_id]
        run_id = project.get("run_id")
        await self._emit(
            EventSchema.TOOL_NODE_STARTED,
            run_id,
            {
                "project_id": project_id,
                "node_id": node["id"],
                "operation": node["operation"],
                "server": node["server"],
            },
        )
        result, reused = await self._run(node, project, project_id)
        if result.get("skipped"):
            await self._emit(
                EventSchema.TOOL_NODE_SKIPPED,
                run_id,
                {
                    "project_id": project_id,
                    "node_id": node["id"],
                    "operation": node["operation"],
                    "reason": result["reason"],
                },
            )
        code = result.get("code")
        logger.info(
            "[TOOL_NODE] project_id=%s node_id=%s operation=%s status=%s code=%s"
            " reused=%s skip_reason=%s",
            project_id,
            node["id"],
            node["operation"],
            result["status"],
            code,
            reused,
            result.get("reason") if result.get("skipped") else None,
        )
        await self._emit(
            EventSchema.TOOL_NODE_FINISHED,
            run_id,
            {
                "project_id": project_id,
                "node_id": node["id"],
                "operation": node["operation"],
                "status": result["status"],
                "code": code,
                "reused": reused,
            },
        )
        return result

    async def _run(self, node, project, project_id):
        agent = ToolNodeAgent(
            node["id"],
            project,
            self.orch.mcp_executor,
            self.orch.tool_registry,
            self.orch.event_emitter,
            lambda: self.orch._is_cancelled(project_id),
        )
        agent.current_task = self._task(node, project_id, project.get("run_id"))
        key = node["writes"][0].strip()
        try:
            agent.ensure_not_cancelled("tool_node_start")
            output = await self._call(node, agent)
            await agent.shared_context.write_context_key(key, output)
        except ToolNodeCancelled:
            return {"status": "cancelled", "node_id": node["id"]}, False
        except ToolNodeSkipped as skipped:
            # Nothing is written, so the next nodes still read the last round.
            result = {"status": "completed", "node_id": node["id"], "skipped": True}
            return {**result, "reason": skipped.reason}, False
        except ValueReferenceError as error:
            return self._failed(node, ToolNodeFailure(error.code)), False
        except NodeBindingsUnavailable as error:
            failure = ToolNodeFailure("node_bindings_unavailable", str(error))
            return self._failed(node, failure), False
        except ToolNodeFailure as failure:
            return self._failed(node, failure), False
        except Exception:
            logger.exception(
                "[TOOL_NODE] project_id=%s node_id=%s dispatched=%s — node raised",
                project_id,
                node["id"],
                agent.dispatched,
            )
            failure = ToolNodeFailure("tool_node_error", None, agent.dispatched)
            return self._failed(node, failure), False
        result = {"status": "completed", "node_id": node["id"], "output": {key: output}}
        return result, not agent.dispatched

    async def _call(self, node, agent):
        bindings = node_bindings(node["id"])
        schema = self._tool_schema(node, agent.shared_context.tenant_id, bindings)
        return await bindings.call_tool_node(node, agent, schema, self.orch.mcp_executor)

    def _tool_schema(self, node, tenant_id, bindings):
        registry = self.orch.tool_registry
        names = {
            tool["name"]
            for tool in registry.tools
            if tool.get("name")
            and tool.get("mcp_server") == node["server"]
            and bindings.tool_operation(tool) == node["operation"]
        }
        schemas = registry.get_schemas_for_agent(
            node["id"], sorted(names), tenant_id=tenant_id
        )
        schema = next(
            (item for item in schemas if item["function"]["name"] in names), None
        )
        if schema is None:
            logger.warning(
                "[TOOL_NODE] node_id=%s operation=%s server=%s tenant=%s — no"
                " enabled tool for this operation",
                node["id"],
                node["operation"],
                node["server"],
                tenant_id,
            )
            raise ToolNodeFailure(
                "tool_unavailable",
                f"No enabled {node['operation']} tool on server {node['server']}",
            )
        return schema

    @staticmethod
    def _task(node, project_id, run_id):
        return TaskSchema.create(
            task_id=f"{project_id}_{node['id']}_{uuid.uuid4().hex[:8]}",
            project_id=project_id,
            task_type=node["binding"],
            description=node.get("description") or "",
            **{
                TaskSchema.WORKFLOW_NODE_ID: node["id"],
                "writes": list(node["writes"]),
                "workflow_phase_label": node.get("phase_label"),
                "context": {"project_id": project_id, "run_id": run_id},
            },
        )

    @staticmethod
    def _failed(node, failure):
        detail = f" — {failure.message}" if failure.message else ""
        result = {
            "status": "failed",
            "reason": failure.code,
            "code": failure.code,
            "error": f"{node['operation']} failed: {failure.code}{detail}",
            "node_id": node["id"],
            "node_type": "tool",
        }
        if failure.outcome_unknown:
            result["outcome_unknown"] = True
        return {**result, **failure.fields}

    async def _emit(self, event_type, run_id, payload):
        try:
            await self.orch.event_emitter.emit(event_type, run_id, payload)
        except Exception as error:
            logger.warning(
                "[TOOL_NODE] event=%s node_id=%s — emit failed: %s",
                event_type,
                payload["node_id"],
                error,
            )
