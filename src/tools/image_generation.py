from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from llm.client import ImageGenerationOutcomeUnknown
from tools.call_scope import scoped_run_id
from tools.image_generation_delivery import deliver_image, run_past_cancellation
from tools.image_generation_spend import price_from_env

logger = logging.getLogger(__name__)

_DEFAULT_IMAGE_MODEL = "google/gemini-2.5-flash-image"
_PROMPT_MAX = 4000


def _tool_error(code: str, message: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"status": "error", "error": {"code": code, "message": message}}
    out.update(extra)
    return out


def _image_model_from_env() -> str:
    return (os.getenv("IMAGE_GEN_MODEL") or "").strip() or _DEFAULT_IMAGE_MODEL


def _chat_model_for_routing(agent: Any, round_model: Optional[str] = None) -> Any:
    if isinstance(round_model, str) and round_model.strip():
        return round_model
    resolve = getattr(agent, "_resolve_project_model", None)
    if callable(resolve):
        return resolve()
    return getattr(agent, "model", None)


def _store_preflight(
    *,
    executor: Any,
    project_id: Any,
    tenant_id: Any,
) -> Optional[str]:
    if not isinstance(project_id, str) or not project_id.strip():
        return "project or attachment store is not available"
    if not tenant_id:
        return "project or attachment store is not available"
    if executor is None:
        return "project or attachment store is not available"
    blob = getattr(executor, "file_blob_store", None)
    configured = getattr(blob, "is_configured", None)
    if not callable(configured) or not configured():
        return "project or attachment store is not available"
    return None


async def generate_image_tool(
    agent: Any, args: Dict[str, Any], *, round_model: Optional[str] = None
) -> Dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt or len(prompt) > _PROMPT_MAX:
        return _tool_error(
            "INPUT_INVALID",
            f"prompt must be a non-empty string of at most {_PROMPT_MAX} characters",
        )

    shared = getattr(agent, "shared_context", None)
    project_id = getattr(shared, "project_id", None)
    run_id = scoped_run_id(shared) or args.get("_run_id")
    image_model = _image_model_from_env()
    amount_usd, rate_source = price_from_env()
    provider_env = (os.getenv("IMAGE_GEN_PROVIDER") or "").strip()
    llm = getattr(agent, "llm_client", None)
    executor = getattr(agent, "mcp_executor", None)
    storage = getattr(executor, "storage", None) if executor is not None else None
    tenant_id = getattr(shared, "tenant_id", None) if shared is not None else None
    if not tenant_id and executor is not None and isinstance(project_id, str) and project_id.strip():
        try:
            tenant_id = await executor._get_project_tenant_id(project_id)
        except Exception as exc:
            logger.warning(
                "[IMAGE] project=%s run=%s — tenant lookup failed type=%s",
                project_id,
                run_id,
                type(exc).__name__,
            )
            tenant_id = None

    preflight_error = _store_preflight(
        executor=executor, project_id=project_id, tenant_id=tenant_id
    )
    if preflight_error is not None:
        logger.warning(
            "[IMAGE] project=%s run=%s model=%s — IMAGE_NOT_SAVED preflight",
            project_id,
            run_id,
            image_model,
        )
        return _tool_error("IMAGE_NOT_SAVED", preflight_error)

    if llm is None or not hasattr(llm, "generate_image"):
        logger.warning(
            "[IMAGE] project=%s run=%s model=%s — IMAGE_GENERATION_FAILED no llm client",
            project_id,
            run_id,
            image_model,
        )
        return _tool_error("IMAGE_GENERATION_FAILED", "image generation client is not available")

    try:
        result = await llm.generate_image(
            _chat_model_for_routing(agent, round_model),
            image_model=image_model,
            prompt=prompt,
        )
    except ImageGenerationOutcomeUnknown as exc:
        detail = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "[IMAGE] project=%s run=%s model=%s provider=%s — IMAGE_GENERATION_FAILED "
            "type=%s error=%s",
            project_id,
            run_id,
            image_model,
            provider_env or "(connection)",
            type(exc).__name__,
            detail[:500],
        )
        return {
            "status": "outcome_unknown",
            "outcome_unknown": True,
            "error": {"code": "IMAGE_GENERATION_FAILED", "message": detail[:500]},
        }
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "[IMAGE] project=%s run=%s model=%s provider=%s — IMAGE_GENERATION_FAILED "
            "type=%s error=%s",
            project_id,
            run_id,
            image_model,
            provider_env or "(connection)",
            type(exc).__name__,
            detail[:500],
        )
        return _tool_error("IMAGE_GENERATION_FAILED", detail[:500])

    return await run_past_cancellation(
        deliver_image(
            result,
            args=args,
            executor=executor,
            storage=storage,
            tenant_id=tenant_id,
            project_id=project_id,
            run_id=run_id,
            amount_usd=amount_usd,
            rate_source=rate_source,
        )
    )
