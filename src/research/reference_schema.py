from copy import deepcopy

from research.bound_fields import bound_arguments

REFERENCE_SCHEMA = {
    "type": "object",
    "properties": {"$value_ref": {"type": "string", "minLength": 1}},
    "required": ["$value_ref"],
    "additionalProperties": False,
}

REFERENCE_INSTRUCTIONS = (
    'Original tool values are selected with {"$value_ref":"id"}. '
    "Use the references returned by tools or supplied in context for URLs, checksums, "
    "receipts and source identifiers, including in final JSON. Do not reconstruct "
    "these values or replace them with REDACTED. AppFactory resolves references and "
    "checks the original MCP schema before execution. GET references are for reading; "
    "PUT references are for writing. Transport URLs never belong in the final answer. "
    "Only successful saved artifacts can be reported as ready. "
    "A result with rejected_before_dispatch=true means the tool was not called: "
    "fix the arguments using error.path and error.message and call it again."
)

OPAQUE_FIELDS = frozenset(
    {
        "url",
        "upload_url",
        "index_url",
        "ontology_url",
        "collection_url",
        "bundle_url",
        "source_bundle_url",
        "manifest_upload_url",
        "result_upload_url",
        "sha256",
        "expected_sha256",
        "bundle_sha256",
        "expected_bundle_sha256",
        "expected_index_sha256",
        "expected_ontology_sha256",
        "expected_collection_sha256",
        "expected_result_sha256",
        "collection_sha256",
        "index_sha256",
        "ontology_sha256",
        "snapshot_sha256",
        "source_bundle_sha256",
        "text_sha256",
        "result_sha256",
        "bundle_receipt",
        "search_receipt",
        "discovery_receipt",
        "stats_receipt",
        "request_id",
        "provider_request_id",
        "search_request_id",
        "source_id",
        "fragment_id",
        "attachment_id",
        "manifest_attachment_id",
        "input_fingerprint",
    }
)

URL_FIELDS = frozenset(
    {
        "url",
        "upload_url",
        "index_url",
        "ontology_url",
        "collection_url",
        "bundle_url",
        "source_bundle_url",
        "manifest_upload_url",
        "result_upload_url",
    }
)

# A document reference belongs to the slot it was captured for. A source or
# checksum reference in a fragment slot reaches the Domain as a whole-batch
# FACT_SOURCE_INVALID that names no fact; a purpose error here names the path.
FRAGMENT_ORIGINS = frozenset({"fragment_id", "fragment_ids"})
SOURCE_ORIGINS = frozenset({"source_id", "source_ids", "attachment_id"})
IDENTITY_SLOTS = {
    "fragment_id": FRAGMENT_ORIGINS,
    "fragment_ids": FRAGMENT_ORIGINS,
    "source_id": SOURCE_ORIGINS,
    "source_ids": SOURCE_ORIGINS,
}

TOOL_DESCRIPTIONS = {
    "index_documents": "Index approved attachment documents into an immutable SQLite artifact. Each document is a JSON object {source_id: that attachment's attachment_id reference, filename, content_type, url: its GET URL reference}; a bare reference is not a document. upload_url is PUT signed for application/vnd.sqlite3.",
    "search_documents": "Search the saved index with its GET index_url and exact expected_index_sha256. Choose queries and source references.",
    "read_document_fragments": "Read selected fragment references from the saved index using its GET URL and exact checksum.",
    "validate_ontology": "Validate and save the ontology as JSON using a PUT URL. Use a semantic version string and the exact expected_base_version, null for the first version.",
    "read_ontology": "Read the approved ontology using its GET URL and approved checksum; preserve its identity and version.",
    "validate_fact_batch": "Validate a facts array against the same index and approved ontology. Supply GET URLs with exact pins and a separate JSON PUT URL. Evidence must quote actual fragments.",
    "build_collection": "Build one immutable collection from pinned index, approved ontology and validated fact batches. Inputs use GET; upload_url uses PUT signed for application/x-sqlite3.",
    "inspect_collection": "Inspect the saved immutable collection with a GET URL and its exact checksum.",
    "query_collection": "Execute read-only SQL against the pinned collection. A result_upload_url, when requested, is a separate JSON PUT URL.",
    "discover_web_sources": "Run every query of the approved plan once. AppFactory fills every search argument (query_plan, period, domains, excluded sources, seed terms, round and request time) from the approved brief and the screened candidates; choose only max_candidates. Each candidate supplies a complete discovery_evidence reference for the snapshot. Snippets are search previews, never evidence.",
    "snapshot_web_sources": "Save one immutable snapshot of the screened candidates. AppFactory fills search_evidence from the selected candidates, query, query_plan_sha256 and discovery_rounds from the approved brief and the screening, and in a second round the base bundle the saved sources are copied from. Supply a PUT upload_url.",
    "read_web_snapshot": "Read the saved snapshot. AppFactory fills bundle_url, expected_bundle_sha256 and bundle_receipt from the saved snapshot; in a publication card it also fills source_ids with the card's source. Paginate with start and max_chars_per_source, at most 20 source_ids per call. Evidence quotes must be copied from these fragments.",
    "sign_snapshot_quotes": "Sign up to 4 verbatim quotes of the card's source in the saved snapshot. AppFactory fills the snapshot bundle and source_id; give each quote as {quote: text copied exactly from read_web_snapshot} or as a {start, end} span of the raw text. Copy start, end, quote and quote_receipt of each returned quote unchanged into the card; a quote that was not signed for this card is rejected.",
    "finalize_news_research": "Finalize decisions against the saved snapshot and independent review. AppFactory fills brief (with query_plan) from the approved brief, source_bundle_url, expected_bundle_sha256 and bundle_receipt from the saved snapshot, decisions.cards from the publication cards, screening from the screened candidates, and critique.date_assessments and critique.reviewed_events from the review; you select decisions.publications, decisions.events, critique.notes and correction_cycle, and supply a PUT upload_url. A successful finalization is reused when correcting its report envelope. An input validation error such as NEWS_EVIDENCE_INVALID saves nothing: correct the named decisions and call it again.",
    "validate_calculator_spec": "Validate one approved calculator spec against the pinned collection and ontology and save its bundle. Pass spec={calculator_id} of an approved proposal: AppFactory substitutes the approved spec and every checksum pin. Supply GET URL references for collection_url and ontology_url and a separate JSON PUT upload_url. A CALCULATOR_* error saves nothing: record it and continue with the next approved calculator; never edit the spec.",
    "render_report": "Render stored source_artifacts with GET URLs and exact checksums. In research workflows AppFactory fills report_data from the saved analysis or news result and replaces any value you pass; the renderer reads facts from artifacts. Each output and manifest needs a separate PUT URL. All requested formats must be ready.",
}


def _reference_description(field):
    if field in URL_FIELDS:
        return "Select the exact URL reference from the matching attachment GET or PUT result."
    origins = IDENTITY_SLOTS.get(field)
    if origins:
        # The model sees only references and field names, and both text_sha256
        # and fragment_id read as "the fragment's SHA-256", so name the field.
        return (
            f"Select a reference that a tool returned in a {' or '.join(sorted(origins))} "
            "field; a reference from any other field, such as text_sha256, is rejected."
        )
    return (
        "Select the original value reference from the same source or saved artifact; "
        "AppFactory restores its exact JSON type."
    )


def reference_schema(schema, *, root=True, field=None):
    if not isinstance(schema, dict):
        return (
            deepcopy(schema)
            if root
            else {"anyOf": [deepcopy(schema), REFERENCE_SCHEMA]}
        )
    result = deepcopy(schema)
    if field in OPAQUE_FIELDS:
        alternatives = [deepcopy(REFERENCE_SCHEMA)]
        if "null" in schema.get("type", []) or any(
            part.get("type") == "null"
            for part in schema.get("anyOf", [])
            if isinstance(part, dict)
        ):
            alternatives.append({"type": "null"})
        return {"anyOf": alternatives, "description": _reference_description(field)}
    for key in (
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
    ):
        if isinstance(result.get(key), dict):
            result[key] = {
                name: reference_schema(
                    child, root=False, field=name if key == "properties" else None
                )
                for name, child in result[key].items()
            }
    for key in (
        "items",
        "additionalProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
    ):
        if isinstance(result.get(key), dict):
            result[key] = reference_schema(result[key], root=False)
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if isinstance(result.get(key), list):
            result[key] = [reference_schema(child, root=True) for child in result[key]]
    if root:
        return result
    return {"anyOf": [result, deepcopy(REFERENCE_SCHEMA)]}


def _document_item():
    reference = {**deepcopy(REFERENCE_SCHEMA)}
    return {
        "type": "object",
        "properties": {
            "source_id": {**reference, "description": "attachment_id reference"},
            "filename": {"type": "string"},
            "content_type": {"type": "string"},
            "url": {**deepcopy(reference), "description": "GET URL reference"},
        },
        "required": ["source_id", "filename", "content_type", "url"],
        "additionalProperties": False,
    }


def _calculator_spec_selector():
    return {
        "type": "object",
        "properties": {
            "calculator_id": {
                "type": "string",
                "minLength": 1,
                "description": "calculator_id of an approved proposal, as a plain string",
            }
        },
        "required": ["calculator_id"],
        "additionalProperties": False,
    }


def _object_schema(root, schema):
    if not isinstance(schema, dict):
        return None
    reference = schema.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/$defs/"):
        return (root.get("$defs") or {}).get(reference.removeprefix("#/$defs/"))
    return schema


def _hide(parameters, field):
    *parents, name = field.split(".")
    schema = parameters
    for parent in parents:
        schema = _object_schema(parameters, schema.get("properties", {}).get(parent))
        if schema is None:
            return
    if isinstance(schema.get("properties"), dict):
        schema["properties"].pop(name, None)
    if isinstance(schema.get("required"), list):
        schema["required"] = [item for item in schema["required"] if item != name]


def agent_reference_tools(tools, operations, task_type=None):
    adapted = deepcopy(tools)
    for tool in adapted:
        function = tool["function"]
        operation = operations[function["name"]]
        parameters = function.get("parameters", {})
        for field in bound_arguments(operation, task_type):
            _hide(parameters, field)
        function["parameters"] = reference_schema(parameters)
        properties = function["parameters"].get("properties", {})
        # The wire schema leaves documents free-form, and a nested reference
        # alternative there reads to models as "pass the attachment reference".
        if operation == "index_documents" and "documents" in properties:
            properties["documents"] = {"type": "array", "items": _document_item()}
        # The approved spec is substituted by AppFactory from the calculator_id, so the
        # reference alternative here reads to models as "pass a spec reference".
        if operation == "validate_calculator_spec" and "spec" in properties:
            properties["spec"] = _calculator_spec_selector()
        description = TOOL_DESCRIPTIONS.get(operation, function.get("description", ""))
        function["description"] = description + " " + REFERENCE_INSTRUCTIONS
    return adapted
