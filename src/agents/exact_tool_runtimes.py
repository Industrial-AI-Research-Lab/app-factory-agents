"""An agent opts into exact tool values (ADR-0022) with ``exact_tool_values``;
the runtime that captures and resolves those values is installed at startup,
so the agent core never imports a domain's operations or fields."""

import logging

logger = logging.getLogger(__name__)

_factory = None


class ExactToolRuntimeUnavailable(RuntimeError):
    pass


def install_exact_tool_runtime(factory) -> None:
    global _factory
    _factory = factory


def create_exact_tool_runtime(agent, tools):
    if _factory is None:
        logger.error(
            "[AGENT] agent=%s — exact_tool_values is set but no exact tool runtime is installed",
            getattr(agent, "agent_id", None),
        )
        raise ExactToolRuntimeUnavailable(
            "exact_tool_values is set but no exact tool runtime is installed"
        )
    return _factory(agent, tools)
