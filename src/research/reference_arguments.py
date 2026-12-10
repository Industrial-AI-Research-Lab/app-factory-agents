from research.output_records import latest_live_record
from storage.tool_value_store import ValueReferenceError
from research.bound_fields import REPORT_ARGUMENTS, bound_arguments
from research.reference_schema import IDENTITY_SLOTS, OPAQUE_FIELDS, URL_FIELDS

PUT_FIELDS = frozenset({"upload_url", "manifest_upload_url", "result_upload_url"})
# Fact properties and conditions are keyed by ontology ids, which may reuse
# names like "url" for extracted text rather than tool values.
FREE_FORM_FIELDS = frozenset({"properties", "conditions"})
ITEM_REFERENCE_FIELDS = frozenset({"source_ids", "fragment_ids", "fact_batch_sha256s"})
ARTIFACT_INPUTS = {
    "bundle_url": ("expected_bundle_sha256", "bundle_receipt"),
    "source_bundle_url": ("expected_bundle_sha256", "bundle_receipt"),
    "index_url": ("expected_index_sha256",),
    "ontology_url": ("expected_ontology_sha256",),
    "collection_url": ("expected_collection_sha256",),
    "url": ("expected_sha256", "sha256"),
}


def agent_selected_arguments(operation, arguments, report_bound, task_type):
    """Drop what AppFactory fills before the origin check, so a retyped receipt
    is replaced by the binding instead of rejected as a literal."""
    if report_bound:
        fields = set(REPORT_ARGUMENTS)
    else:
        fields = set(bound_arguments(operation, task_type))
    selected = {key: value for key, value in arguments.items() if key not in fields}
    for field in fields:
        parent, _, child = field.partition(".")
        if child and isinstance(selected.get(parent), dict):
            selected[parent] = {
                key: value for key, value in selected[parent].items() if key != child
            }
    return unpinned_source_artifacts(selected) if report_bound else selected


def unpinned_source_artifacts(arguments):
    artifacts = arguments.get("source_artifacts")
    if not isinstance(artifacts, list):
        return arguments
    return {
        **arguments,
        "source_artifacts": [
            (
                {key: value for key, value in item.items() if key != "expected_sha256"}
                if isinstance(item, dict)
                else item
            )
            for item in artifacts
        ],
    }


async def pin_source_artifacts(runtime, selected, resolved):
    # The checksum always comes from the artifact the GET URL points at:
    # agents kept pairing the ontology URL with another artifact's checksum.
    for item, target in zip(
        selected.get("source_artifacts") or [], resolved.get("source_artifacts") or []
    ):
        token = item.get("url") if isinstance(item, dict) else None
        if not isinstance(token, dict) or not isinstance(target, dict):
            continue
        origin = (await runtime.store.get_record(token["$value_ref"]))["provenance"]
        artifact = await latest_live_record(
            runtime, None, "artifact", attachment_id=origin.get("attachment_id")
        )
        if artifact is not None:
            target["expected_sha256"] = artifact["value"].get("sha256")


async def check_artifact_pairs(runtime, original, resolved, path="$"):
    if isinstance(original, list):
        for index, item in enumerate(original):
            if isinstance(resolved, list) and index < len(resolved):
                await check_artifact_pairs(
                    runtime, item, resolved[index], f"{path}[{index}]"
                )
        return
    if (
        not isinstance(original, dict)
        or not isinstance(resolved, dict)
        or "$value_ref" in original
    ):
        return
    for url_field, pin_fields in ARTIFACT_INPUTS.items():
        token = original.get(url_field)
        if not isinstance(token, dict) or set(token) != {"$value_ref"}:
            continue
        url = await runtime.store.get_record(
            token["$value_ref"], path=f"{path}.{url_field}"
        )
        attachment_id = url["provenance"].get("attachment_id")
        if not attachment_id:
            continue
        for pin_field in pin_fields:
            pin = original.get(pin_field)
            if not isinstance(pin, dict) or set(pin) != {"$value_ref"}:
                if pin_field in resolved:
                    artifact = await latest_live_record(
                        runtime, None, "artifact", attachment_id=attachment_id
                    )
                    if artifact is None:
                        raise ValueReferenceError(
                            "ARTIFACT_REFERENCE_REQUIRED", f"{path}.{pin_field}"
                        )
                    value_key = (
                        "bundle_receipt" if pin_field == "bundle_receipt" else "sha256"
                    )
                    if artifact["value"].get(value_key) != resolved[pin_field]:
                        raise ValueReferenceError(
                            "ARTIFACT_REFERENCE_MISMATCH", f"{path}.{pin_field}"
                        )
                continue
            record = await runtime.store.get_record(
                pin["$value_ref"], path=f"{path}.{pin_field}"
            )
            if record["provenance"].get("attachment_id") != attachment_id:
                raise ValueReferenceError(
                    "ARTIFACT_REFERENCE_MISMATCH", f"{path}.{pin_field}"
                )
            if record["value"] != resolved.get(pin_field):
                raise ValueReferenceError(
                    "ARTIFACT_REFERENCE_MISMATCH", f"{path}.{pin_field}"
                )
    for key, child in original.items():
        if key in resolved:
            await check_artifact_pairs(runtime, child, resolved[key], f"{path}.{key}")


async def check_output_references(runtime, output, path="$"):
    if isinstance(output, dict):
        if "$value_ref" in output:
            record = await runtime.store.get_record(output["$value_ref"], path=path)
            if record["provenance"].get("kind") == "error":
                raise ValueReferenceError("DIAGNOSTIC_REFERENCE_IN_OUTPUT", path)
            if (
                record["provenance"].get("method")
                and record["provenance"].get("field") == "url"
            ):
                raise ValueReferenceError("TRANSPORT_URL_IN_OUTPUT", path)
            return
        for key, value in output.items():
            if key in URL_FIELDS - {"url"}:
                raise ValueReferenceError("TRANSPORT_URL_IN_OUTPUT", f"{path}.{key}")
            await check_output_references(runtime, value, f"{path}.{key}")
    elif isinstance(output, list):
        for index, value in enumerate(output):
            await check_output_references(runtime, value, f"{path}[{index}]")


async def check_reference_origins(runtime, value, path="$", field=None):
    if isinstance(value, dict) and "$value_ref" in value:
        record = await runtime.store.get_record(value["$value_ref"], path=path)
        origin = record["provenance"]
        if origin.get("method") and origin.get("field") == "url":
            if field not in URL_FIELDS:
                raise ValueReferenceError("VALUE_REFERENCE_PURPOSE", path)
            method = "PUT" if field in PUT_FIELDS else "GET"
            if origin["method"] != method:
                raise ValueReferenceError("VALUE_REFERENCE_METHOD", path)
        accepted = IDENTITY_SLOTS.get(field)
        if accepted and origin.get("field") not in accepted:
            raise ValueReferenceError(
                "VALUE_REFERENCE_PURPOSE",
                path,
                f"This argument takes a reference captured as "
                f"{' or '.join(sorted(accepted))}; the one given was captured "
                f"as {origin.get('field') or 'an unnamed value'}.",
            )
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FREE_FORM_FIELDS:
                continue
            if (
                key in OPAQUE_FIELDS
                and child is not None
                and not (isinstance(child, dict) and set(child) == {"$value_ref"})
            ):
                raise ValueReferenceError("VALUE_REFERENCE_REQUIRED", f"{path}.{key}")
            await check_reference_origins(runtime, child, f"{path}.{key}", key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            if field in ITEM_REFERENCE_FIELDS and not (
                isinstance(child, dict) and set(child) == {"$value_ref"}
            ):
                raise ValueReferenceError(
                    "VALUE_REFERENCE_REQUIRED", f"{path}[{index}]"
                )
            await check_reference_origins(runtime, child, f"{path}[{index}]", field)
