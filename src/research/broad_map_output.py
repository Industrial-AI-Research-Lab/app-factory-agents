import logging
from copy import deepcopy
from typing import Any

from research.broad_capture import discovery_rows
from research.broad_context import ROUND_FIELDS, item_source_id
from research.broad_rounds import MAX_SELECTED
from research.output_records import artifact_fields
from research.context_access import as_object, read_context
from storage.tool_value_store import ValueReferenceError

logger = logging.getLogger(__name__)

# A round-2 node runs after its upstream tool node, which writes nothing when
# the round is skipped; the round stamp on the upstream value tells the two apart.
MAP_ROUNDS = {
    "news_broad_screen": 1,
    "news_broad_screen_round2": 2,
    "news_broad_card": 1,
    "news_broad_card_round2": 2,
}
SCREEN_BINDINGS = frozenset({"news_broad_screen", "news_broad_screen_round2"})


def _known(binding: str) -> None:
    if binding not in MAP_ROUNDS:
        raise ValueReferenceError("unknown_map_binding", "$.binding")


def _batch_rows(outputs: list, field: str) -> list:
    rows = []
    for batch, output in enumerate(outputs):
        if not isinstance(output, dict):
            raise ValueReferenceError("invalid_map_output", f"$[{batch}]")
        value = output.get(field, [])
        if not isinstance(value, list):
            raise ValueReferenceError("invalid_map_output", f"$[{batch}].{field}")
        rows.extend(value)
    return rows


def _first_by_source(rows: list, field: str, known: dict) -> dict:
    kept = {}
    for index, row in enumerate(rows):
        path = f"$.{field}[{index}]"
        source_id = row.get("source_id") if isinstance(row, dict) else None
        if not isinstance(source_id, str):
            raise ValueReferenceError(
                "invalid_map_output", path, "Each row needs a source_id string."
            )
        if source_id not in known:
            raise ValueReferenceError(
                "unknown_reference",
                f"{path}.source_id",
                "Select or reject only the source_ids of the candidates given.",
            )
        kept.setdefault(source_id, (index, row))
    return kept


def _screened(outputs: list, known: dict) -> tuple[dict, dict]:
    selected = _first_by_source(_batch_rows(outputs, "selected"), "selected", known)
    rejected = _first_by_source(_batch_rows(outputs, "rejected"), "rejected", known)
    for source_id, (index, _) in selected.items():
        if source_id in rejected:
            raise ValueReferenceError(
                "invalid_map_output",
                f"$.selected[{index}].source_id",
                "A source is either selected or rejected, never both.",
            )
    return selected, rejected


def check_map_item(binding: str, output, item) -> None:
    """Refuses a screening answer that names a source outside its own batch,
    both selects and rejects one, or leaves one of the batch unanswered;
    other bindings accept every answer."""
    _known(binding)
    if binding not in SCREEN_BINDINGS:
        return
    batch = item if isinstance(item, list) else [item]
    known = {
        row["source_id"]: index
        for index, row in enumerate(batch)
        if isinstance(row, dict) and isinstance(row.get("source_id"), str)
    }
    selected, rejected = _screened([output], known)
    answered = selected.keys() | rejected.keys()
    missing = [source_id for source_id in known if source_id not in answered]
    if missing:
        raise ValueReferenceError(
            "invalid_map_output",
            "$.selected",
            "Put every candidate of the batch in selected or rejected; missing: "
            + ", ".join(missing),
        )


def _union(*lists) -> list:
    merged = []
    for items in lists:
        for item in items if isinstance(items, list) else ():
            if item not in merged:
                merged.append(deepcopy(item))
    return merged


def merge_screen_batches(outputs: list, discovery: dict) -> dict:
    """Selected rows are rebuilt from the discovery evidence; where batches
    answer for the same source, the first answer wins.
    Rejected rows carry the round's request_id."""
    evidence = {}
    for row, provenance in discovery_rows(discovery, "$.web_discovery"):
        evidence.setdefault(provenance["source_id"], row)
    rank = {source_id: index for index, source_id in enumerate(evidence)}
    selected, rejected = _screened(outputs, rank)
    return {
        "selected": [
            deepcopy(evidence[source_id])
            for source_id in sorted(selected, key=rank.__getitem__)[:MAX_SELECTED]
        ],
        "rejected": [
            {**deepcopy(rejected[source_id][1]), "request_id": discovery["request_id"]}
            for source_id in sorted(rejected, key=rank.__getitem__)
        ],
        "limitations": _union(*(output.get("limitations") for output in outputs)),
    }


def _screened_round(previous: Any, outputs: list, discovery: dict) -> dict:
    merged = merge_screen_batches(outputs, discovery)
    current = artifact_fields(discovery, ROUND_FIELDS, "$.web_discovery")
    screened_now = {row["source_id"] for row, _ in discovery_rows(discovery, "$")}
    earlier = {"selected": [], "rejected": [], "limitations": [], "rounds": []}
    if previous is not None:
        previous = as_object(previous, "$.web_candidates")
        # A re-entered round replaces its own rows; rounds never share sources
        # because round 2 excludes every source round 1 screened.
        for field in ("selected", "rejected"):
            earlier[field] = [
                deepcopy(row)
                for row in previous.get(field) or []
                if isinstance(row, dict) and row.get("source_id") not in screened_now
            ]
        earlier["limitations"] = previous.get("limitations") or []
        rounds = as_object(previous.get("discovery"), "$.web_candidates.discovery")
        earlier["rounds"] = [
            deepcopy(item)
            for item in rounds.get("rounds") or []
            if isinstance(item, dict)
            and item.get("request_id") != current["request_id"]
        ]
    return {
        "status": "ok",
        "discovery": {**current, "rounds": earlier["rounds"] + [deepcopy(current)]},
        "selected": (earlier["selected"] + merged["selected"])[:MAX_SELECTED],
        "rejected": earlier["rejected"] + merged["rejected"],
        "limitations": _union(earlier["limitations"], merged["limitations"]),
    }


def _carded_round(previous: Any, outputs: list, items: list) -> list:
    cards = {}
    if previous is not None:
        if not isinstance(previous, list):
            raise ValueReferenceError("invalid_research_context", "$.source_cards")
        for card in previous:
            if isinstance(card, dict) and isinstance(card.get("source_id"), str):
                cards[card["source_id"]] = deepcopy(card)
    for index, (output, item) in enumerate(zip(outputs, items, strict=True)):
        if not isinstance(output, dict):
            raise ValueReferenceError("invalid_map_output", f"$[{index}]")
        card = deepcopy(output)
        card["source_id"] = item_source_id(item, f"$.map_item[{index}]")
        cards[card["source_id"]] = card
    return [cards[source_id] for source_id in sorted(cards)]


async def _round_ran(agent: Any, binding: str) -> bool:
    if MAP_ROUNDS[binding] == 1:
        return True
    upstream = "web_discovery" if binding in SCREEN_BINDINGS else "web_snapshot"
    saved = await read_context(agent, upstream)
    return isinstance(saved, dict) and saved.get("round") == 2


async def bound_map_items(agent: Any, binding: str, items: list) -> list:
    _known(binding)
    if await _round_ran(agent, binding):
        return items
    logger.info(
        "[MAP] project_id=%s binding=%s items=%s — upstream round skipped;"
        " running no items",
        getattr(agent.shared_context, "project_id", None),
        binding,
        len(items),
    )
    return []


async def bind_map_output(
    agent: Any, binding: str, outputs: list, node: dict, items: list
) -> Any:
    """The value the map node writes: the round merged into what earlier
    rounds wrote under the same key."""
    _known(binding)
    key = node["writes"][0].strip()
    previous = await read_context(agent, key) if MAP_ROUNDS[binding] == 2 else None
    if not await _round_ran(agent, binding):
        if previous is None:
            raise ValueReferenceError("missing_research_context", f"$.{key}")
        return previous
    if binding in SCREEN_BINDINGS:
        discovery = as_object(await read_context(agent, "web_discovery"), "$.web_discovery")
        return _screened_round(previous, outputs, discovery)
    return _carded_round(previous, outputs, items)
