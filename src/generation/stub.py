from __future__ import annotations

from generation.adapter import ValidateFn, WorkflowGeneratorAdapter
from generation.schemas import (
    AdapterAvailability,
    Catalog,
    GenerationRequest,
    Proposal,
    ProposalNewAgent,
    ProposalNewAgentConfig,
    ProposalWorkflow,
)
from schemas.configuration_schemas import WorkflowEdge, WorkflowNode

STUB_GENERATOR_ID = "stub"
_STUB_AGENT_KEY = "stub_agent"


class StubWorkflowGeneratorAdapter(WorkflowGeneratorAdapter):
    @property
    def id(self) -> str:
        return STUB_GENERATOR_ID

    @property
    def display_name(self) -> str:
        return "Stub generator"

    def availability(self) -> AdapterAvailability:
        return AdapterAvailability(available=True)

    async def propose(
        self,
        request: GenerationRequest,
        catalog: Catalog,
        validate: ValidateFn,
    ) -> Proposal:
        return self._proposal(request.task_description)

    async def revise(
        self,
        proposal: Proposal,
        feedback: str,
        catalog: Catalog,
        validate: ValidateFn,
    ) -> Proposal:
        note = (feedback or "").strip()
        warnings = list(proposal.warnings)
        if note:
            warnings.append(f"stub_revise_noted:{note[:200]}")
        return proposal.model_copy(update={"warnings": warnings, "generator_id": self.id})

    def _proposal(self, task_description: str) -> Proposal:
        prompt = (
            "Stub agent for workflow-generation contract tests. "
            f"Task: {task_description.strip()[:500]}"
        )
        return Proposal(
            generator_id=self.id,
            agents=[
                ProposalNewAgent(
                    key=_STUB_AGENT_KEY,
                    config=ProposalNewAgentConfig(
                        type="worker",
                        name=_STUB_AGENT_KEY,
                        system_prompt=prompt,
                    ),
                )
            ],
            workflow=ProposalWorkflow(
                id="stub_workflow",
                name="Stub workflow",
                description="Minimal direct-agent DAG from stub generator",
                nodes=[
                    WorkflowNode(id="start", type="start"),
                    WorkflowNode(
                        id="work",
                        type="phase",
                        agent_selection="direct",
                        agent_type=_STUB_AGENT_KEY,
                        description=task_description.strip()[:200] or "stub work",
                    ),
                    WorkflowNode(id="end", type="end"),
                ],
                edges=[
                    WorkflowEdge(source="start", target="work"),
                    WorkflowEdge(source="work", target="end"),
                ],
            ),
        )
