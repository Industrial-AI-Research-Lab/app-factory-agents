from __future__ import annotations

import logging
import os
from decimal import Decimal, DecimalException, InvalidOperation
from typing import Any, Dict, Optional, Tuple

from bson.decimal128 import Decimal128

from storage.spend_ledger_store import SpendEntry

logger = logging.getLogger(__name__)

_DEFAULT_PRICE = Decimal("0.039")
_MAX_PRICE_USD = Decimal("1000")
SPEND_UNCONFIRMED_MSG = (
    "The image was generated and charged, but saving its expense could not "
    "be confirmed. Use the image; do not repeat the call to repair "
    "accounting. Report the accounting warning."
)
SPEND_UNCONFIRMED = {
    "status": "unknown",
    "code": "SPEND_LEDGER_WRITE_UNCONFIRMED",
    "message": SPEND_UNCONFIRMED_MSG,
}


def price_from_env() -> Tuple[Optional[Decimal], str]:
    raw = os.getenv("IMAGE_GEN_PRICE_USD")
    if raw is None or not str(raw).strip():
        return _DEFAULT_PRICE, "default"
    text = str(raw).strip()
    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError):
        return None, "unknown"
    if value.is_nan() or value.is_infinite() or value <= 0:
        return None, "unknown"
    if value > _MAX_PRICE_USD:
        return None, "unknown"
    try:
        Decimal128(value)
    except DecimalException:
        return None, "unknown"
    return value, "env"


async def record_image_spend(
    *,
    storage: Any,
    tenant_id: str,
    project_id: str,
    run_id: Optional[str],
    task_id: Optional[str],
    tool_call_id: Optional[str],
    provider: str,
    amount_usd: Optional[Decimal],
    rate_source: str,
    request_id: str,
    images: int = 1,
) -> Tuple[Optional[str], Dict[str, Any]]:
    if amount_usd is None:
        logger.warning(
            "[SPEND] kind=image project=%s run=%s request_id=%s — price unknown",
            project_id,
            run_id,
            request_id,
        )
    entry = SpendEntry(
        tenant_id=tenant_id,
        project_id=project_id,
        run_id=run_id,
        task_id=task_id,
        node_id=None,
        tool_call_id=tool_call_id,
        kind="image",
        provider=provider,
        units={"images": images},
        amount_usd=amount_usd,
        usd_per_credit=None,
        rate_source=rate_source,
        charge_op_id=request_id,
    )
    try:
        row = await storage.spend_ledger_store.record(entry)
    except Exception as exc:
        logger.exception(
            "[SPEND] kind=image project=%s run=%s request_id=%s — ledger write failed",
            project_id,
            run_id,
            request_id,
        )
        return None, {
            **SPEND_UNCONFIRMED,
            "message": f"{SPEND_UNCONFIRMED_MSG} ({type(exc).__name__})",
        }
    return row.get("_id"), {"status": "recorded"}


async def notify_image_spend(
    storage: Any, *, project_id: Optional[str], run_id: Optional[str]
) -> None:
    if not run_id or storage is None:
        return
    try:
        from orchestration.spend_control import notify_spend_recorded

        await notify_spend_recorded(storage, project_id=project_id, run_id=run_id)
    except Exception:
        logger.exception(
            "[SPEND] kind=image project=%s run=%s — notify_spend_recorded failed",
            project_id,
            run_id,
        )
