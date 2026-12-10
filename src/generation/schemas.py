from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from llm.agent_model_params import DEFAULT_AGENT_MODEL
from schemas.configuration_schemas import AGENT_ID_PATTERN, WorkflowEdge, WorkflowNode


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_description: str = Field(..., min_length=1)
    agents: Union[Literal["all"], List[str]] = "all"
    tools: Union[Literal["all"], List[str]] = "all"
    constraints: Optional[Dict[str, Any]] = None
    generator_id: Optional[str] = None


class CatalogAgent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    tools: List[str] = Field(default_factory=list)
    delegation_targets: List[str] = Field(default_factory=list)


class CatalogTool(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = Field(default_factory=dict)


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agents: List[CatalogAgent] = Field(default_factory=list)
    tools: List[CatalogTool] = Field(default_factory=list)


class ProposalNewAgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = "worker"
    name: str
    system_prompt: str
    model: str = DEFAULT_AGENT_MODEL
    allowed_tools: List[str] = Field(default_factory=list)
    allowed_mcp_tools: List[str] = Field(default_factory=list)
    allowed_delegation_targets: Optional[List[str]] = None
    output_save_key: Optional[str] = None


class ProposalExistingAgent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["existing"] = "existing"
    id: str


class ProposalNewAgent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["new"] = "new"
    key: str = Field(..., pattern=AGENT_ID_PATTERN)
    config: ProposalNewAgentConfig


ProposalAgent = Annotated[
    Union[ProposalExistingAgent, ProposalNewAgent],
    Field(discriminator="kind"),
]


class ProposalWorkflow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., pattern=AGENT_ID_PATTERN)
    name: str
    description: str = ""
    nodes: List[WorkflowNode]
    edges: List[WorkflowEdge]


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agents: List[ProposalAgent]
    workflow: ProposalWorkflow
    warnings: List[str] = Field(default_factory=list)
    missing_capabilities: List[str] = Field(default_factory=list)
    generator_id: str


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    path: str
    message: str


class AdapterAvailability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available: bool
    unavailable_reason: Optional[str] = None


class GeneratorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    available: bool
    unavailable_reason: Optional[str] = None
    is_default: bool = False
