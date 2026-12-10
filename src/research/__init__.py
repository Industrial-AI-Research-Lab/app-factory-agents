"""Research workflows (exact tool values, bound tool and map nodes, the
knowledge follow-up and ontology review) plug into the core registries;
``install`` is called once by each entry point that builds an orchestrator."""


def install() -> None:
    # Imported here: any research.<module> import runs this file first, and
    # eager imports would drag the runtime and orchestration in with it.
    from agents.exact_tool_runtimes import install_exact_tool_runtime
    from api.approval_reviews import install_approval_review
    from api.followup_scopes import install_followup_scope
    from orchestration.node_bindings import install_node_bindings
    from research import api_hooks, node_bindings
    from research.agent_runtime import AgentToolRuntime

    install_exact_tool_runtime(AgentToolRuntime)
    install_node_bindings(node_bindings)
    install_followup_scope(api_hooks)
    install_approval_review(api_hooks)
