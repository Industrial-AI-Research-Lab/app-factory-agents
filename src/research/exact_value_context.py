import json
import re
from copy import deepcopy
from urllib.parse import parse_qsl, urlsplit

from research.broad_capture import EVIDENCE_FIELDS
from research.output_records import latest_live_record
from research.reference_arguments import ITEM_REFERENCE_FIELDS
from storage.tool_value_store import ValueReferenceError
from research.reference_schema import OPAQUE_FIELDS

DISCOVERY_EVIDENCE_KEYS = frozenset({"request_id", *EVIDENCE_FIELDS})
REFERENCE_TEXT = re.compile(r'\{\s*"\$value_ref"\s*:\s*"([^"\\]+)"\s*\}')

# Follow-up text is kept in the conversation and shown to people, and a
# signed URL in it grants access to the file until it expires. Article
# links stay: follow-ups cite them.
FILE_LINK = "<ссылка на файл>"
FILE_URL_FIELDS = frozenset({"upload_url", "bundle_url", "source_bundle_url"})
SIGNATURE_PARAMETERS = frozenset(
    {"x-amz-signature", "x-amz-credential", "signature", "sig", "token"}
)


def _signed_url(value):
    if not isinstance(value, str):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        # Unparseable, so its query cannot be checked: hide any http(s) value.
        return value.lower().startswith(("http://", "https://"))
    if parts.scheme not in ("http", "https"):
        return False
    query = parse_qsl(parts.query, keep_blank_values=True)
    return any(name.lower() in SIGNATURE_PARAMETERS for name, _ in query)


def _without_file_links(value, field=None):
    if field in FILE_URL_FIELDS or _signed_url(value):
        return FILE_LINK
    if isinstance(value, dict):
        return {key: _without_file_links(item, key) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_file_links(item) for item in value]
    return value


async def materialize_reference_text(store, text):
    parts, last = [], 0
    for match in REFERENCE_TEXT.finditer(text):
        try:
            record = await store.get_record(match.group(1))
        except ValueReferenceError:
            continue
        origin = record["provenance"]
        linked = origin.get("method") or origin.get("field") in FILE_URL_FIELDS
        value = FILE_LINK if linked else _without_file_links(record["value"])
        shown = (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )
        parts += [text[last : match.start()], shown]
        last = match.end()
    return "".join([*parts, text[last:]])


async def _discovery_evidence_reference(runtime, value):
    # A candidate row saved into shared context is the evidence discovery
    # signed; handing the next phase that record's reference lets it select
    # a candidate as one value instead of retyping seven signed fields.
    record = await latest_live_record(
        runtime,
        "discover_web_sources",
        "discovery_evidence",
        request_id=value["request_id"],
        source_id=value["source_id"],
    )
    if record is None or record["value"] != value:
        return None
    return {"$value_ref": record["_id"]}


async def project_context_values(runtime, value, provenance, path="$"):
    if isinstance(value, dict):
        if "$value_ref" in value:
            await runtime.references.resolve(value, path=path)
            return deepcopy(value)
        if set(value) == DISCOVERY_EVIDENCE_KEYS:
            reference = await _discovery_evidence_reference(runtime, value)
            if reference is not None:
                return reference
        artifact_id = value.get("attachment_id")
        if not artifact_id and "filename" in value:
            artifact_id = value.get("id")
        if isinstance(artifact_id, str):
            provenance = {**provenance, "attachment_id": artifact_id}
        result = {}
        for key, item in value.items():
            # An attachment listed as {id, filename} names the attachment by `id`,
            # so it is captured as the attachment id that source slots accept.
            field = "attachment_id" if key == "id" and item == artifact_id else key
            field_provenance = {**provenance, "field": field, "path": f"{path}.{key}"}
            if isinstance(item, dict) and "$value_ref" in item:
                result[key] = await project_context_values(
                    runtime, item, field_provenance, f"{path}.{key}"
                )
            elif key in OPAQUE_FIELDS or (key == "id" and isinstance(artifact_id, str)):
                result[key] = await runtime.store.put(item, field_provenance)
            elif key in ITEM_REFERENCE_FIELDS and isinstance(item, list):
                result[key] = [
                    await runtime.store.put(element, field_provenance)
                    for element in item
                ]
            else:
                result[key] = await project_context_values(
                    runtime, item, field_provenance, f"{path}.{key}"
                )
        return result
    if isinstance(value, list):
        return [
            await project_context_values(runtime, item, provenance, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    return value
