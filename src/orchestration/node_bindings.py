"""A tool node, and a map node with ``binding``, hand the domain part of
their work to bindings installed at startup; the engine owns only the node
lifecycle, events and context writes."""

import logging
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class NodeBindings(Protocol):
    def tool_operation(self, tool: dict) -> str: ...

    async def call_tool_node(self, node: dict, agent: Any, schema: dict, executor: Any) -> Any:
        """Returns the output the node writes; raises ToolNodeFailure,
        ToolNodeSkipped or ValueReferenceError."""

    async def bound_map_items(self, holder: Any, binding: str, items: list) -> list: ...

    def check_map_item(self, binding: str, output: Any, item: Any) -> None: ...

    async def bind_map_output(
        self, holder: Any, binding: str, outputs: list, node: dict, batches: Any
    ) -> Any: ...

    def bound_output_fields(self, task_type: str) -> tuple[str, ...]: ...


class NodeBindingsUnavailable(Exception):
    pass


_bindings: NodeBindings | None = None


def install_node_bindings(bindings: NodeBindings) -> None:
    global _bindings
    _bindings = bindings


def node_bindings(node_id: str) -> NodeBindings:
    if _bindings is None:
        logger.error("[ENGINE] node_id=%s — node needs bindings but none are installed", node_id)
        raise NodeBindingsUnavailable(f"node '{node_id}' needs bindings but none are installed")
    return _bindings


def bound_output_fields(task_type: str) -> tuple[str, ...]:
    return () if _bindings is None else _bindings.bound_output_fields(task_type)
