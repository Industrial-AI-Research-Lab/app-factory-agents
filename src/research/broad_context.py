import logging
from copy import deepcopy
from typing import Any

from research.context_access import as_object, read_context, text
from research.exact_attachment_io import fresh_url
from research.task_types import current_map_item
from storage.tool_value_store import ValueReferenceError

logger = logging.getLogger(__name__)

SNAPSHOT_PATH = "$.web_snapshot.snapshot"
CANDIDATES_PATH = "$.web_candidates"
ROUND_FIELDS = ("request_id", "plan_sha256", "stats", "stats_receipt")


async def _saved_web_snapshot(agent: Any) -> dict:
    saved = await read_context(agent, "web_snapshot")
    if saved is None:
        raise ValueReferenceError("missing_research_context", "$.web_snapshot")
    return as_object(saved, "$.web_snapshot")


async def saved_snapshot(agent: Any) -> dict:
    saved = await _saved_web_snapshot(agent)
    return as_object(saved.get("snapshot"), SNAPSHOT_PATH)


async def base_snapshot_block(agent: Any) -> dict:
    """The first-round `{round, snapshot}` a second-round snapshot builds on.
    Once round 2 has written web_snapshot, its own block is the result, so
    the first round is read from the `base` it kept."""
    saved = await _saved_web_snapshot(agent)
    if saved.get("round") == 2:
        base = as_object(saved.get("base"), "$.web_snapshot.base")
        as_object(base.get("snapshot"), "$.web_snapshot.base.snapshot")
        return deepcopy(base)
    snapshot = as_object(saved.get("snapshot"), SNAPSHOT_PATH)
    return {"round": saved.get("round"), "snapshot": deepcopy(snapshot)}


async def screened_candidates(agent: Any) -> dict:
    saved = await read_context(agent, "web_candidates")
    if saved is None:
        raise ValueReferenceError("missing_research_context", CANDIDATES_PATH)
    saved = as_object(saved, CANDIDATES_PATH)
    for field in ("selected", "rejected"):
        if not isinstance(saved.get(field), list):
            raise ValueReferenceError(
                "invalid_research_context", f"{CANDIDATES_PATH}.{field}"
            )
    discovery = as_object(saved.get("discovery"), f"{CANDIDATES_PATH}.discovery")
    rounds = discovery.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueReferenceError(
            "invalid_research_context", f"{CANDIDATES_PATH}.discovery.rounds"
        )
    return saved


def item_source_id(item: Any, path: str) -> str:
    source_id = item.get("source_id") if isinstance(item, dict) else item
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueReferenceError("missing_research_context", path)
    return source_id


def map_item_source_id(agent: Any) -> str:
    return item_source_id(current_map_item(agent), "$.map_item")


async def pin_bundle(
    agent: Any, arguments: dict, snapshot: dict, url_field: str = "bundle_url"
) -> None:
    attachment_id = text(snapshot, "attachment_id", SNAPSHOT_PATH)
    arguments["expected_bundle_sha256"] = text(snapshot, "sha256", SNAPSHOT_PATH)
    arguments["bundle_receipt"] = text(snapshot, "bundle_receipt", SNAPSHOT_PATH)
    arguments[url_field] = await fresh_url(
        agent, attachment_id, "GET", f"$.{url_field}"
    )
