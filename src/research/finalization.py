import hashlib
import json

from research.output_records import latest_live_record
from research.bound_fields import BOUND_ARGUMENTS
from research.reference_schema import URL_FIELDS

PAID_OPERATIONS = frozenset({"discover_web_sources", "snapshot_web_sources"})
PAID_DIGEST_EXCLUDED = frozenset({"upload_url", "requested_at"})
# Signed anew for every attempt; the base checksum and receipt name the bundle.
PAID_DIGEST_EXCLUDED_NESTED = {"base_bundle": "bundle_url"}


async def finalization_digest(runtime, original, resolved, operation):
    async def identity(selected, value):
        if isinstance(value, list):
            return [
                await identity(
                    (
                        selected[index]
                        if isinstance(selected, list) and index < len(selected)
                        else None
                    ),
                    item,
                )
                for index, item in enumerate(value)
            ]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            if key == "upload_url":
                continue
            token = selected.get(key) if isinstance(selected, dict) else None
            if key in URL_FIELDS and isinstance(token, dict) and "$value_ref" in token:
                record = await runtime.store.get_record(token["$value_ref"])
                result[key] = record["provenance"].get("attachment_id", item)
            else:
                result[key] = await identity(token, item)
        return result

    # A URL AppFactory binds is signed anew for every attempt; the pinned
    # checksum and receipt already name what it points at.
    signed_here = set(BOUND_ARGUMENTS.get(operation, ())) & URL_FIELDS
    resolved = {key: value for key, value in resolved.items() if key not in signed_here}
    return _sha256_json(await identity(original, resolved))


def paid_input_digest(operation, arguments):
    """Identity of a paid call: the prepared arguments minus the upload target
    and the request clock, so a retry that writes elsewhere is the same call."""
    identity = {
        key: value
        for key, value in arguments.items()
        if key not in PAID_DIGEST_EXCLUDED
    }
    for parent, child in PAID_DIGEST_EXCLUDED_NESTED.items():
        if isinstance(identity.get(parent), dict):
            identity[parent] = {
                key: value for key, value in identity[parent].items() if key != child
            }
    return _sha256_json({"operation": operation, "arguments": identity})


def _sha256_json(value):
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


async def saved_finalization(runtime, digest, operation):
    return await latest_live_record(runtime, operation, input_digest=digest)
