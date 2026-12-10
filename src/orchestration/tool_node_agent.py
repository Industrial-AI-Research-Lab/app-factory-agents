import asyncio
import logging

from orchestration.workflow_task_lifecycle import cancel_and_await

logger = logging.getLogger(__name__)


class ToolNodeCancelled(Exception):
    pass


class ToolNodeSkipped(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class ToolNodeFailure(Exception):
    def __init__(self, code, message=None, outcome_unknown=False, **fields):
        super().__init__(code)
        self.code = code
        self.message = message
        self.outcome_unknown = outcome_unknown
        self.fields = fields


class ToolNodeAgent:
    """What the exact tool runtime and node bindings read from an agent.

    A tool node has no model and no conversation; the runtime only needs the
    run scope, the current task and a way to dispatch one call."""

    def __init__(self, node_id, project, executor, registry, emitter, cancelled):
        self.shared_context = project["shared_context"]
        self.agent_id = f"{node_id}@{self.shared_context.project_id}"
        self.config = {}
        self.current_task = None
        self.mcp_executor = executor
        self.tool_registry = registry
        self.event_emitter = emitter
        self.token = project.get("token")
        self.cancelled = cancelled
        self.dispatched = False

    def ensure_not_cancelled(self, location="operation"):
        if self.cancelled():
            logger.info(
                "[TOOL_NODE] agent=%s location=%s — project cancelled",
                self.agent_id,
                location,
            )
            raise ToolNodeCancelled()

    async def execute_tool(
        self, name, params, *, public_params=None, result_transform=None
    ):
        self.ensure_not_cancelled("tool_dispatch")
        self.dispatched = True
        call = asyncio.ensure_future(
            self.mcp_executor.execute_tool(name, self.shared_context.project_id, params)
        )
        waiter = (
            asyncio.ensure_future(self.token.wait()) if self.token is not None else None
        )
        try:
            done, _ = await asyncio.wait(
                {task for task in (call, waiter) if task is not None},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if call not in done:
                raise ToolNodeCancelled()
            result = call.result()
        finally:
            await cancel_and_await((call, waiter), label=f"tool_node:{name}")
        if result_transform is not None:
            result = await result_transform(result)
        return result
