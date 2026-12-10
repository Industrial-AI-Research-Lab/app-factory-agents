from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from research.broad_context import (
    ROUND_FIELDS,
    map_item_source_id,
    pin_bundle,
    saved_snapshot,
    screened_candidates,
)
from research.broad_rounds import (
    RoundSkipped,
    base_bundle,
    second_discovery,
    second_snapshot,
)
from research.output_records import latest_live_record
from research.context_access import (
    approved_output,
    as_object,
    read_context,
    required,
    text,
)
from research.task_types import current_task_type
from storage.tool_value_store import ValueReferenceError
from research.bound_fields import bound_arguments

__all__ = ["RoundSkipped", "bind_broad_arguments", "utc_now"]

BRIEF_PATH = "$.workflow_approval.data.agent_result.output.brief"
BROAD_OPERATIONS = frozenset(
    {
        "discover_web_sources",
        "snapshot_web_sources",
        "read_web_snapshot",
        "sign_snapshot_quotes",
        "finalize_news_research",
    }
)
BRIEF_DISCOVERY_FIELDS = ("query_plan", "start_date", "end_date", "exclude_domains")
REQUESTED_AT_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Brief fields that steer AppFactory's own nodes; the finalizer's brief schema
# forbids unknown fields.
AppFactory_BRIEF_FIELDS = frozenset({"snowball_round", "max_candidates"})
DEFAULT_MAX_CANDIDATES = 400
BRIEF_GATE = "approve_brief"


async def _approved_brief(agent: Any) -> dict:
    output = approved_output(await read_context(agent, "workflow_approval"), BRIEF_GATE)
    return as_object(
        output.get("brief"), "$.workflow_approval.data.agent_result.output.brief"
    )


# final_result_ready requires every note to repeat its finding field for field,
# so the saved finding is copied instead of trusting the model to retype it.
NOTE_FINDING_FIELDS = ("source_ids", "event_ids", "issue", "action")


def _notes_answering(findings: Any, notes: Any) -> list:
    if not isinstance(findings, list) or not all(
        isinstance(finding, dict) and isinstance(finding.get("id"), str)
        for finding in findings
    ):
        raise ValueReferenceError("invalid_research_context", "$.web_review.findings")
    ids = [finding["id"] for finding in findings]
    by_id: dict | None = {} if isinstance(notes, list) else None
    for note in notes if by_id is not None else []:
        if (
            not isinstance(note, dict)
            or not isinstance(note.get("id"), str)
            or note["id"] in by_id
        ):
            by_id = None
            break
        by_id[note["id"]] = note
    if by_id is None or set(by_id) != set(ids):
        raise ValueReferenceError(
            "critique_notes_mismatch",
            "$.critique.notes",
            f"critique.notes must hold exactly one note for each reviewer finding id {ids}, "
            "each with resolution and resolution_reason.",
        )
    return [
        {
            **by_id[finding["id"]],
            **{
                key: deepcopy(finding[key])
                for key in NOTE_FINDING_FIELDS
                if key in finding
            },
        }
        for finding in findings
    ]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def requested_at() -> str:
    return utc_now().astimezone(timezone.utc).strftime(REQUESTED_AT_FORMAT)


async def plan_brief(agent: Any) -> dict:
    brief = await _approved_brief(agent)
    required(brief, "query_plan", BRIEF_PATH)
    return brief


async def _bind_discovery(agent: Any, arguments: dict, task_type: str | None) -> None:
    brief = await plan_brief(agent)
    for field in BRIEF_DISCOVERY_FIELDS:
        arguments[field] = required(brief, field, BRIEF_PATH)
    arguments["include_domains"] = deepcopy(brief.get("include_domains") or [])
    arguments["exclude_source_ids"] = []
    arguments["seed_terms"] = []
    arguments["round"] = 1
    arguments["max_candidates"] = brief.get("max_candidates") or DEFAULT_MAX_CANDIDATES
    if task_type == "news_broad_discover_round2":
        await second_discovery(agent, brief, arguments)
    arguments["requested_at"] = requested_at()


async def _discovery_evidence(runtime: Any, selected: list) -> list:
    if runtime is None:
        raise ValueReferenceError("missing_research_artifact", "$.discover_web_sources")
    evidence = []
    for index, row in enumerate(selected):
        path = f"$.web_candidates.selected[{index}]"
        source_id = text(as_object(row, path), "source_id", path)
        record = await latest_live_record(
            runtime,
            "discover_web_sources",
            "discovery_evidence",
            source_id=source_id,
        )
        if record is None:
            raise ValueReferenceError("unknown_reference", path)
        evidence.append(deepcopy(record["value"]))
    return evidence


async def _bind_snapshot(
    agent: Any, arguments: dict, runtime: Any, task_type: str | None
) -> None:
    brief = await _approved_brief(agent)
    arguments["query"] = required(brief, "query", BRIEF_PATH)
    candidates = await screened_candidates(agent)
    selected = candidates["selected"]
    rounds = [
        {
            field: required(
                as_object(item, f"$.web_candidates.discovery.rounds[{index}]"),
                field,
                f"$.web_candidates.discovery.rounds[{index}]",
            )
            for field in ROUND_FIELDS
        }
        for index, item in enumerate(candidates["discovery"]["rounds"])
    ]
    snapshot = None
    if task_type == "news_broad_snapshot_round2":
        selected, snapshot = await second_snapshot(agent, candidates)
    arguments["search_evidence"] = await _discovery_evidence(runtime, selected)
    arguments["query_plan_sha256"] = rounds[0]["plan_sha256"]
    arguments["discovery_rounds"] = rounds
    arguments["requested_at"] = requested_at()
    if snapshot is not None:
        arguments["base_bundle"] = await base_bundle(agent, snapshot)


async def _source_cards(agent: Any) -> list:
    cards = await read_context(agent, "source_cards")
    if not isinstance(cards, list):
        raise ValueReferenceError("missing_research_context", "$.source_cards")
    return [
        {
            key: deepcopy(value)
            for key, value in as_object(card, f"$.source_cards[{index}]").items()
            if key != "quotes"
        }
        for index, card in enumerate(cards)
    ]


async def _bind_finalize(agent: Any, arguments: dict) -> None:
    brief = await plan_brief(agent)
    arguments["brief"] = {
        key: deepcopy(value)
        for key, value in brief.items()
        if key not in AppFactory_BRIEF_FIELDS
    }
    review = as_object(await read_context(agent, "web_review"), "$.web_review")
    critique = as_object(arguments.get("critique"), "$.critique")
    for field in ("date_assessments", "reviewed_events"):
        value = required(review, field, "$.web_review")
        if not isinstance(value, list):
            raise ValueReferenceError(
                "invalid_research_context", f"$.web_review.{field}"
            )
        critique[field] = value
    critique["notes"] = _notes_answering(
        required(review, "findings", "$.web_review"), critique.get("notes")
    )
    decisions = as_object(arguments.get("decisions"), "$.decisions")
    decisions["cards"] = await _source_cards(agent)
    candidates = await screened_candidates(agent)
    arguments["screening"] = {
        "selected": len(candidates["selected"]),
        "rejected": len(candidates["rejected"]),
    }
    snapshot = await saved_snapshot(agent)
    await pin_bundle(agent, arguments, snapshot, "source_bundle_url")


async def bind_broad_arguments(
    agent: Any, operation: str, arguments: dict, runtime: Any
) -> None:
    task_type = current_task_type(agent)
    if operation == "discover_web_sources":
        await _bind_discovery(agent, arguments, task_type)
        return
    if operation == "snapshot_web_sources":
        await _bind_snapshot(agent, arguments, runtime, task_type)
        return
    if operation == "finalize_news_research":
        await _bind_finalize(agent, arguments)
        return
    if not bound_arguments(operation, task_type):
        return
    pinned_source = None
    if operation == "sign_snapshot_quotes" or task_type == "news_broad_card":
        pinned_source = map_item_source_id(agent)
    await pin_bundle(agent, arguments, await saved_snapshot(agent))
    if operation == "sign_snapshot_quotes":
        arguments["source_id"] = pinned_source
    elif pinned_source is not None:
        arguments["source_ids"] = [pinned_source]
