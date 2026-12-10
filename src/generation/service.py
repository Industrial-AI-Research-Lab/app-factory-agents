from __future__ import annotations

import logging
from typing import Any, List, Optional

from generation.adapter import ValidateFn, WorkflowGeneratorAdapter
from generation.catalog import CatalogBuilder
from generation.defaults import read_default_generator_id
from generation.errors import GenerationError
from generation.registry import get_adapter, list_adapters
from generation.schemas import (
    Catalog,
    GenerationRequest,
    GeneratorInfo,
    Proposal,
    ValidationIssue,
)
from generation.validator import ModelResolver, validate_proposal

logger = logging.getLogger(__name__)


class GenerationService:
    def __init__(
        self,
        storage: Any,
        *,
        catalog_builder: Optional[CatalogBuilder] = None,
        resolve_model: Optional[ModelResolver] = None,
    ):
        self._storage = storage
        self._catalog_builder = catalog_builder or CatalogBuilder(storage)
        self._resolve_model = resolve_model

    def list_generators(self) -> List[GeneratorInfo]:
        default_id = read_default_generator_id()
        items: List[GeneratorInfo] = []
        for adapter in list_adapters():
            availability = adapter.availability()
            items.append(
                GeneratorInfo(
                    id=adapter.id,
                    display_name=adapter.display_name,
                    available=availability.available,
                    unavailable_reason=availability.unavailable_reason,
                    is_default=bool(default_id) and adapter.id == default_id,
                )
            )
        return items

    async def propose(self, tenant_id: str, request: GenerationRequest) -> Proposal:
        adapter = self._resolve_adapter(request.generator_id)
        catalog = await self._catalog_builder.build(tenant_id, request)
        validate = self._make_validate(catalog)
        proposal = await adapter.propose(request, catalog, validate)
        return await self._finish(tenant_id, adapter, proposal, catalog, attempt="propose")

    async def revise(
        self,
        tenant_id: str,
        proposal: Proposal,
        feedback: str,
        request: GenerationRequest,
    ) -> Proposal:
        adapter = self._resolve_adapter(proposal.generator_id)
        catalog = await self._catalog_builder.build(tenant_id, request)
        validate = self._make_validate(catalog)
        revised = await adapter.revise(proposal, feedback, catalog, validate)
        return await self._finish(tenant_id, adapter, revised, catalog, attempt="revise")

    def _resolve_adapter(self, generator_id: Optional[str]) -> WorkflowGeneratorAdapter:
        chosen = (generator_id or "").strip() or None
        if chosen is None:
            default_id = read_default_generator_id()
            if default_id is None:
                raise GenerationError(
                    "generator_not_configured",
                    "WORKFLOW_GENERATOR_DEFAULT is unset and generator_id was not provided",
                )
            if get_adapter(default_id) is None:
                raise GenerationError(
                    "generator_not_configured",
                    f"WORKFLOW_GENERATOR_DEFAULT={default_id!r} is not a registered generator",
                )
            chosen = default_id
        adapter = get_adapter(chosen)
        if adapter is None:
            raise GenerationError(
                "unknown_generator",
                f"Unknown generator_id={chosen!r}",
            )
        availability = adapter.availability()
        if not availability.available:
            reason = availability.unavailable_reason or "adapter unavailable"
            raise GenerationError(
                "adapter_unavailable",
                f"Generator {chosen!r} is unavailable: {reason}",
            )
        return adapter

    def _make_validate(self, catalog: Catalog) -> ValidateFn:
        async def _validate(proposal: Proposal):
            return await validate_proposal(
                proposal,
                catalog,
                storage=self._storage,
                resolve_model=self._resolve_model,
            )

        return _validate

    async def _finish(
        self,
        tenant_id: str,
        adapter: WorkflowGeneratorAdapter,
        proposal: Proposal,
        catalog: Catalog,
        *,
        attempt: str,
    ) -> Proposal:
        proposal = proposal.model_copy(update={"generator_id": adapter.id})
        issues = await validate_proposal(
            proposal,
            catalog,
            storage=self._storage,
            resolve_model=self._resolve_model,
        )
        logger.info(
            "[WF_GEN] attempt=%s generator=%s tenant=%s errors=%s",
            attempt,
            adapter.id,
            tenant_id,
            len(issues),
        )
        if issues:
            raise GenerationError(
                "validation_failed",
                f"Proposal failed validation with {len(issues)} issue(s)",
                issues=issues,
            )
        return proposal
