import logging
import re
from collections import Counter
from typing import Any

from orchestration.tool_node_agent import ToolNodeSkipped
from research.broad_context import (
    SNAPSHOT_PATH,
    base_snapshot_block,
    screened_candidates,
)
from research.context_access import read_context, text
from research.exact_attachment_io import fresh_url
from storage.tool_value_store import ValueReferenceError

logger = logging.getLogger(__name__)

MAX_SELECTED = 160
MAX_SEED_TERMS = 30
# Discovery refuses a longer search query, so one such name would fail the round.
MAX_SEED_TERM_CHARS = 400
ENTITY_GROUPS = ("companies", "products", "objects", "technologies")
# A source that failed as SOURCE_TOO_LARGE in round 1 fails again in round 2,
# so it is not offered twice.
NOT_RETRIED_FAILURES = frozenset({"SOURCE_TOO_LARGE"})
# Discovery refuses a seed term with a control character, and one card typo
# must not fail the whole round.
CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")
WHITESPACE_RUN = re.compile(r"\s+")


class RoundSkipped(ToolNodeSkipped):
    pass


def seed_terms(cards: list) -> list[str]:
    """Entity names of cards that are not off_topic, most frequent first, one
    spelling per name ignoring case (the first one met)."""
    counts: Counter = Counter()
    spelling: dict[str, str] = {}
    for card in cards:
        if not isinstance(card, dict) or card.get("relevance") == "off_topic":
            continue
        entities = card.get("entities")
        if not isinstance(entities, dict):
            continue
        for group in ENTITY_GROUPS:
            names = entities.get(group)
            for name in names if isinstance(names, list) else ():
                if not isinstance(name, str):
                    continue
                name = CONTROL_CHARACTERS.sub(" ", name)
                name = WHITESPACE_RUN.sub(" ", name).strip()
                if not name or len(name) > MAX_SEED_TERM_CHARS:
                    continue
                key = name.casefold()
                spelling.setdefault(key, name)
                counts[key] += 1
    ranked = sorted(counts, key=lambda key: (-counts[key], key))
    return [spelling[key] for key in ranked[:MAX_SEED_TERMS]]


def first_round_rows(candidates: dict, field: str) -> list:
    """Rows screened in round 1: round 2 rebuilds its request from these only,
    so a re-entered second discovery sends the call it sent before."""
    request_id = candidates["discovery"]["rounds"][0].get("request_id")
    return [
        row
        for row in candidates[field]
        if isinstance(row, dict)
        and row.get("request_id") == request_id
        and isinstance(row.get("source_id"), str)
    ]


def _skip(agent: Any, reason: str) -> RoundSkipped:
    logger.info(
        "[ROUND2] project_id=%s reason=%s — second round skipped",
        getattr(agent.shared_context, "project_id", None),
        reason,
    )
    return RoundSkipped(reason)


async def second_discovery(agent: Any, brief: dict, arguments: dict) -> None:
    if brief.get("snowball_round") is not True:
        raise _skip(agent, "snowball_round_off")
    candidates = await screened_candidates(agent)
    selected = first_round_rows(candidates, "selected")
    if len(selected) >= MAX_SELECTED:
        raise _skip(agent, "selected_full")
    cards = await read_context(agent, "source_cards")
    if not isinstance(cards, list):
        raise ValueReferenceError("missing_research_context", "$.source_cards")
    selected_ids = {row["source_id"] for row in selected}
    terms = seed_terms(
        [
            card
            for card in cards
            if isinstance(card, dict) and card.get("source_id") in selected_ids
        ]
    )
    if not terms:
        raise _skip(agent, "no_seed_terms")
    rejected = first_round_rows(candidates, "rejected")
    arguments["exclude_source_ids"] = sorted(
        selected_ids | {row["source_id"] for row in rejected}
    )
    arguments["seed_terms"] = terms
    arguments["round"] = 2


async def second_snapshot(agent: Any, candidates: dict) -> tuple[list, dict]:
    """The selected rows round 2 sends and the round-1 snapshot they build
    on: every saved source again (copied from the base bundle) plus the ones
    round 1 did not save, except those that did not fit."""
    discovery = await read_context(agent, "web_discovery")
    discovered = isinstance(discovery, dict) and discovery.get("round") == 2
    if not discovered or len(candidates["discovery"]["rounds"]) < 2:
        raise _skip(agent, "discovery_skipped")
    base = (await base_snapshot_block(agent))["snapshot"]
    oversized = {
        failure.get("url")
        for failure in base.get("failures") or []
        if isinstance(failure, dict) and failure.get("code") in NOT_RETRIED_FAILURES
    }
    rows = [
        row
        for row in candidates["selected"]
        if not (isinstance(row, dict) and row.get("url") in oversized)
    ]
    saved = set(base.get("source_ids") or [])
    if all(isinstance(row, dict) and row.get("source_id") in saved for row in rows):
        raise _skip(agent, "no_new_sources")
    return rows, base


async def base_bundle(agent: Any, snapshot: dict) -> dict:
    path = SNAPSHOT_PATH
    attachment_id = text(snapshot, "attachment_id", path)
    return {
        "bundle_url": await fresh_url(
            agent, attachment_id, "GET", "$.base_bundle.bundle_url"
        ),
        "expected_bundle_sha256": text(snapshot, "sha256", path),
        "bundle_receipt": text(snapshot, "bundle_receipt", path),
    }
