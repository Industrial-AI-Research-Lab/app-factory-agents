from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any, Awaitable, Callable

from storage.spend_limit import known_exceeds_limit, normalize_spend_limit_usd

logger = logging.getLogger(__name__)

_SpendStopFn = Callable[..., Awaitable[None] | None]
_spend_stop_requester: _SpendStopFn | None = None


def register_spend_stop_requester(fn: _SpendStopFn | None) -> None:
    global _spend_stop_requester
    _spend_stop_requester = fn


async def notify_spend_recorded(
    storage: Any,
    *,
    project_id: str | None,
    run_id: str | None,
) -> None:
    """Errors are logged and swallowed."""
    if not run_id or storage is None:
        return
    try:
        run = await storage.get_run(run_id)
        if not isinstance(run, dict):
            return
        limit = normalize_spend_limit_usd(run.get("spend_limit_usd"))
        if limit is None:
            return
        ledger = getattr(storage, "spend_ledger_store", None)
        if ledger is None:
            return
        summary = await ledger.run_spend_summary(run_id)
        if not isinstance(summary, dict):
            return
        known = summary["known_total_usd"]
        unknown = int(summary.get("unknown_count") or 0)
        if not known_exceeds_limit(known, limit):
            return
        requester = _spend_stop_requester
        if requester is None:
            logger.warning(
                "[SPEND_LIMIT] run_id=%s known=%s limit=%s — over limit but no stop requester",
                run_id,
                known,
                limit,
            )
            return
        result = requester(
            project_id or run.get("project_id") or "",
            limit_usd=limit,
            known_usd=known if isinstance(known, Decimal) else Decimal(str(known)),
            unknown_count=unknown,
            run_id=run_id,
        )
        if hasattr(result, "__await__"):
            await result
    except Exception:
        logger.exception(
            "[SPEND_LIMIT] project_id=%s run_id=%s — notify_spend_recorded failed",
            project_id,
            run_id,
        )
