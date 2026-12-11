from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Dict, Optional, TypeVar

from tools.image_generation_spend import (
    SPEND_UNCONFIRMED,
    notify_image_spend,
    record_image_spend,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def run_past_cancellation(work: Awaitable[T]) -> T:
    """Runs ``work`` to its end even when the caller is cancelled, then re-raises the cancel.

    Any stop (budget, the user's Stop or the run timeout) waits here until the image and
    its spend row are saved: the gateway has already charged for it.
    """
    task = asyncio.ensure_future(work)
    interrupted: Optional[asyncio.CancelledError] = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            interrupted = exc
    if interrupted is not None:
        raise interrupted
    return task.result()


def _data_url_parts(data_url: str) -> tuple[str, str] | None:
    if not isinstance(data_url, str) or not data_url.startswith("data:") or "," not in data_url:
        return None
    header, payload = data_url.split(",", 1)
    if ";base64" not in header or not payload:
        return None
    return header[5:].split(";", 1)[0].strip() or "image/png", payload


def _not_saved(model: str, request_id: str, message: str) -> Dict[str, Any]:
    return {
        "status": "outcome_unknown",
        "outcome_unknown": True,
        "error": {"code": "IMAGE_NOT_SAVED", "message": message},
        "model": model,
        "request_id": request_id,
    }


def _no_image(model: str, request_id: str, model_text: str) -> Dict[str, Any]:
    message = "gateway returned no image"
    if model_text:
        message = f"{message}; the model replied: {model_text}"
    return {
        "status": "error",
        "error": {"code": "IMAGE_NOT_RETURNED", "message": message[:500]},
        "model": model,
        "request_id": request_id,
    }


def _not_returned(model: str, request_id: str, message: str) -> Dict[str, Any]:
    return {
        "status": "outcome_unknown",
        "outcome_unknown": True,
        "error": {"code": "IMAGE_NOT_RETURNED", "message": message},
        "model": model,
        "request_id": request_id,
    }


async def deliver_image(
    result: Any,
    *,
    args: Dict[str, Any],
    executor: Any,
    storage: Any,
    tenant_id: Any,
    project_id: Any,
    run_id: Any,
    amount_usd: Any,
    rate_source: str,
) -> Dict[str, Any]:
    request_id, served_model = result.request_id, result.served_model
    connection_provider = getattr(result, "connection_provider", None) or "image"

    returned_image = bool(result.images)
    spend_recording: Dict[str, Any] = dict(SPEND_UNCONFIRMED)
    entry_id: Optional[str] = None
    notify_after = False
    if storage is not None and hasattr(storage, "spend_ledger_store") and tenant_id and project_id:
        entry_id, spend_recording = await record_image_spend(
            storage=storage,
            tenant_id=str(tenant_id),
            project_id=str(project_id),
            run_id=run_id if isinstance(run_id, str) else None,
            task_id=args.get("_task_id") if isinstance(args.get("_task_id"), str) else None,
            tool_call_id=(
                args.get("_tool_call_id") if isinstance(args.get("_tool_call_id"), str) else None
            ),
            provider=connection_provider,
            amount_usd=amount_usd if returned_image else None,
            rate_source=rate_source if returned_image else "unknown",
            request_id=request_id,
            images=1 if returned_image else 0,
        )
        notify_after = spend_recording.get("status") == "recorded"
    else:
        logger.warning(
            "[IMAGE] project=%s run=%s request_id=%s — ledger skipped missing tenant/storage",
            project_id,
            run_id,
            request_id,
        )

    try:
        if not returned_image:
            logger.warning(
                "[IMAGE] project=%s run=%s model=%s request_id=%s — IMAGE_NOT_RETURNED no image",
                project_id,
                run_id,
                served_model,
                request_id,
            )
            return _no_image(served_model, request_id, getattr(result, "text", "") or "")

        parts = _data_url_parts(result.images[0])
        if parts is None:
            logger.warning(
                "[IMAGE] project=%s run=%s model=%s request_id=%s — IMAGE_NOT_RETURNED",
                project_id,
                run_id,
                served_model,
                request_id,
            )
            return _not_returned(
                served_model, request_id, "gateway image was not a base64 data URL"
            )
        mime_type, b64 = parts

        try:
            stored = await executor._store_result_files(
                {"files": [{"kind": "image", "mime_type": mime_type, "data": b64}]},
                project_id,
                "generate_image",
            )
        except Exception as exc:
            logger.warning(
                "[IMAGE] project=%s run=%s model=%s request_id=%s — IMAGE_NOT_SAVED error=%s",
                project_id,
                run_id,
                served_model,
                request_id,
                type(exc).__name__,
            )
            return _not_saved(served_model, request_id, str(exc)[:500])

        files = stored.get("files") if isinstance(stored, dict) else None
        file0 = files[0] if isinstance(files, list) and files else {}
        attachment_id = file0.get("attachment_id") if isinstance(file0, dict) else None
        if not attachment_id or file0.get("error"):
            reason = file0.get("error") if isinstance(file0, dict) else "not stored"
            logger.warning(
                "[IMAGE] project=%s run=%s model=%s request_id=%s — IMAGE_NOT_SAVED",
                project_id,
                run_id,
                served_model,
                request_id,
            )
            return _not_saved(served_model, request_id, str(reason)[:500])

        if entry_id and storage is not None and hasattr(storage, "spend_ledger_store"):
            try:
                await storage.spend_ledger_store.attach_artifact(entry_id, attachment_id)
            except Exception:
                logger.exception(
                    "[SPEND] entry=%s attachment=%s — artifact back-link not written",
                    entry_id,
                    attachment_id,
                )

        size_bytes = file0.get("size_bytes")
        logger.info(
            "[IMAGE] project=%s run=%s model=%s request_id=%s bytes=%s attachment=%s",
            project_id,
            run_id,
            served_model,
            request_id,
            size_bytes,
            attachment_id,
        )
        return {
            "status": "success",
            "attachment_id": attachment_id,
            "filename": file0.get("filename"),
            "mime_type": file0.get("mime_type") or mime_type,
            "size_bytes": size_bytes,
            "model": served_model,
            "request_id": request_id,
            "spend_recording": spend_recording,
        }
    finally:
        if notify_after:
            await notify_image_spend(
                storage, project_id=str(project_id) if project_id else None, run_id=run_id
            )
