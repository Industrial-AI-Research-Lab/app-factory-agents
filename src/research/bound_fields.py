from research.report_bindings import REPORT_DATA_SOURCES

# AppFactory fills these arguments from the approved brief, the screened
# candidates, the discovery records and the saved snapshot. Shown to the model
# as required wire fields, a light model spends a turn per attempt inventing
# them, so the model-facing schema omits them. A dotted name is a field of an
# object argument.
BOUND_ARGUMENTS = {
    "discover_web_sources": (
        "query_plan",
        "start_date",
        "end_date",
        "exclude_domains",
        "include_domains",
        "exclude_source_ids",
        "seed_terms",
        "requested_at",
        "round",
        "max_candidates",
    ),
    "snapshot_web_sources": (
        "search_evidence",
        "query",
        "query_plan_sha256",
        "discovery_rounds",
        "requested_at",
        "base_bundle",
    ),
    "read_web_snapshot": ("bundle_url", "expected_bundle_sha256", "bundle_receipt"),
    "sign_snapshot_quotes": (
        "bundle_url",
        "expected_bundle_sha256",
        "bundle_receipt",
        "source_id",
    ),
    "finalize_news_research": (
        "brief",
        "expected_bundle_sha256",
        "bundle_receipt",
        "source_bundle_url",
        "decisions.cards",
        "screening",
    ),
}

# A card task reads only the source its map item names.
MAP_ITEM_ARGUMENTS = {("read_web_snapshot", "news_broad_card"): ("source_ids",)}

# The render binding overwrites these from the saved result in these task types.
# Shown, they are either discarded or, with report_data a plain object and no
# reference to it, refused as "a saved object I may not reconstruct".
REPORT_ARGUMENTS = ("report_data", "expected_result_sha256")
REPORT_BOUND_TASK_TYPES = frozenset(REPORT_DATA_SOURCES)

# The output binding rebuilds these blocks from the captured tool records and
# the saved context, so a reference the model mistyped inside them must not
# fail the phase.
BOUND_OUTPUT_FIELDS = {
    "knowledge_design_calculators": ("collection_sha256",),
    "knowledge_build_calculators": ("collection_sha256", "calculator_sha256s"),
    "news_broad_discover": ("discovery",),
    "news_broad_discover_round2": ("discovery",),
    "news_broad_screen": ("discovery",),
    "news_broad_snapshot": ("snapshot",),
    "news_broad_snapshot_round2": ("snapshot",),
    "news_broad_card": ("source_id",),
    "news_broad_research": ("brief", "snapshot"),
    "news_broad_review": ("snapshot_sha256", "reviewed_events"),
    "news_broad_finalize": (
        "brief",
        "snapshot",
        "reviewer_findings",
        "decisions",
        "critique",
        "final_result",
    ),
}

# The broad finalizer's decisions and critique come from its own tool call,
# so a rerun with a corrected call changes them; the rest of a bound block
# is copied from saved context and comes back the same on every rerun.
TOOL_ARGUMENT_OUTPUT_FIELDS = {
    "news_broad_finalize": ("decisions", "critique"),
}
CONTEXT_FILLED_SUBFIELDS = {
    "news_broad_finalize": ("critique.date_assessments", "critique.reviewed_events"),
}


def context_filled_output_fields(task_type: str | None) -> tuple[str, ...]:
    """Output fields a rerun of the task cannot change, so a validator
    error there is AppFactory's, not the model's."""
    own = TOOL_ARGUMENT_OUTPUT_FIELDS.get(task_type, ())
    fields = tuple(
        field for field in BOUND_OUTPUT_FIELDS.get(task_type, ()) if field not in own
    )
    return fields + CONTEXT_FILLED_SUBFIELDS.get(task_type, ())


def bound_arguments(operation: str, task_type: str | None) -> tuple[str, ...]:
    if not task_type:
        return ()
    report = (
        REPORT_ARGUMENTS
        if operation == "render_report" and task_type in REPORT_BOUND_TASK_TYPES
        else ()
    )
    return (
        BOUND_ARGUMENTS.get(operation, ())
        + MAP_ITEM_ARGUMENTS.get((operation, task_type), ())
        + report
    )
