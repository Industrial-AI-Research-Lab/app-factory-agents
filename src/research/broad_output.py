from copy import deepcopy

from research.broad_bindings import plan_brief
from research.broad_capture import signed_card_quotes
from research.broad_context import (
    base_snapshot_block,
    map_item_source_id,
    saved_snapshot,
)
from research.final_output import final_output
from research.output_records import (
    ARTIFACT_FIELDS,
    artifact_fields,
    captured_body,
    live_records,
    required_live_record,
)
from research.context_access import as_object, read_context, required
from storage.tool_value_store import ValueReferenceError

DISCOVERY_ROUNDS = {"news_broad_discover": 1, "news_broad_discover_round2": 2}
SNAPSHOT_ROUNDS = {"news_broad_snapshot": 1, "news_broad_snapshot_round2": 2}
BROAD_TASK_TYPES = frozenset(
    {
        *DISCOVERY_ROUNDS,
        *SNAPSHOT_ROUNDS,
        "news_broad_card",
        "news_broad_research",
        "news_broad_review",
        "news_broad_finalize",
    }
)
SNAPSHOT_FIELDS = ARTIFACT_FIELDS + (
    "bundle_receipt",
    "request_id",
    "source_ids",
    "query_plan_sha256",
    "failures",
    "created_at",
    "copied_source_ids",
)


async def _snapshot_block(runtime):
    record = await required_live_record(runtime, "snapshot_web_sources", "artifact")
    snapshot = artifact_fields(captured_body(record), SNAPSHOT_FIELDS, "$.snapshot")
    # The server reports its own digest for information; reuse is decided by
    # the digest AppFactory computed for this call.
    digest = record["provenance"].get("input_digest")
    if not isinstance(digest, str) or not digest:
        raise ValueReferenceError(
            "invalid_research_artifact", "$.snapshot.input_digest"
        )
    snapshot["input_digest"] = digest
    copied = snapshot["copied_source_ids"]
    if not isinstance(snapshot["source_ids"], list) or not isinstance(copied, list):
        raise ValueReferenceError("invalid_research_artifact", "$.snapshot.source_ids")
    snapshot["new_source_ids"] = sorted(set(snapshot["source_ids"]) - set(copied))
    return snapshot


async def _bind_card(runtime, output):
    source_id = map_item_source_id(runtime.agent)
    output["source_id"] = source_id
    quotes = output.get("quotes")
    if not isinstance(quotes, list):
        return
    records = await live_records(runtime, "sign_snapshot_quotes", scope="task")
    output["quotes"] = signed_card_quotes(
        [captured_body(record) for record in records], source_id, quotes
    )


async def bind_broad_output(runtime, output, task_type):
    if task_type in DISCOVERY_ROUNDS:
        record = await required_live_record(runtime, "discover_web_sources", "result")
        output.update(captured_body(record))
        output["round"] = DISCOVERY_ROUNDS[task_type]
        return
    if task_type in SNAPSHOT_ROUNDS:
        if SNAPSHOT_ROUNDS[task_type] == 2:
            # Read before this node overwrites web_snapshot: a re-entered
            # round 2 must rebuild the same call from the same base.
            output["base"] = await base_snapshot_block(runtime.agent)
        output["snapshot"] = await _snapshot_block(runtime)
        output["round"] = SNAPSHOT_ROUNDS[task_type]
        return
    if task_type == "news_broad_card":
        await _bind_card(runtime, output)
        return
    snapshot = await saved_snapshot(runtime.agent)
    if task_type == "news_broad_review":
        output["snapshot_sha256"] = required(
            snapshot, "sha256", "$.web_snapshot.snapshot"
        )
        saved = as_object(
            await read_context(runtime.agent, "web_research_result"),
            "$.web_research_result",
        )
        decisions = as_object(saved.get("decisions"), "$.web_research_result.decisions")
        output["reviewed_events"] = required(
            decisions, "events", "$.web_research_result.decisions"
        )
        return
    brief = await plan_brief(runtime.agent)
    if task_type == "news_broad_research":
        output["brief"] = deepcopy(brief)
        output["snapshot"] = deepcopy(snapshot)
        return
    await final_output(runtime, output, brief, snapshot, "finalize_news_research")
