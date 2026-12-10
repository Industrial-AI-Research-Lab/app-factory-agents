from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Sequence

from generation.schemas import (
    AdapterAvailability,
    Catalog,
    GenerationRequest,
    Proposal,
    ValidationIssue,
)

ValidateFn = Callable[[Proposal], Awaitable[Sequence[ValidationIssue]]]


class WorkflowGeneratorAdapter(ABC):
    @property
    @abstractmethod
    def id(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def display_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def availability(self) -> AdapterAvailability:
        raise NotImplementedError

    @abstractmethod
    async def propose(
        self,
        request: GenerationRequest,
        catalog: Catalog,
        validate: ValidateFn,
    ) -> Proposal:
        raise NotImplementedError

    @abstractmethod
    async def revise(
        self,
        proposal: Proposal,
        feedback: str,
        catalog: Catalog,
        validate: ValidateFn,
    ) -> Proposal:
        raise NotImplementedError
