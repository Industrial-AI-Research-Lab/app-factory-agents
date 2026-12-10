from copy import deepcopy

from bson.errors import BSONError
from pymongo.errors import PyMongoError

from research.tool_envelope import result_body
from storage.tool_value_store import ValueReferenceError

SCOPES = frozenset({"run", "task"})
ARTIFACT_FIELDS = ("attachment_id", "filename", "sha256")


async def _candidate_rows(runtime, operation, kind, scope, include_unpaired, fields):
    if scope not in SCOPES:
        raise ValueError(f"unknown record scope {scope!r}")
    query = {**runtime.store.scope, "provenance.kind": kind}
    if operation is not None:
        query["provenance.operation"] = operation
    if scope == "task":
        if not isinstance(runtime.task_id, str) or not runtime.task_id:
            raise ValueReferenceError("missing_research_task", "$.task_id")
        query["provenance.task_id"] = runtime.task_id
    query.update({f"provenance.{key}": value for key, value in fields.items()})
    try:
        rows = await runtime.store.collection.find(query).to_list(length=None)
    except (PyMongoError, BSONError):
        raise ValueReferenceError("reference_storage_failed", "$.output") from None
    # A result whose artifact or evidence could not be paired still cost a
    # paid call, so it counts against a repeat, but nothing binds to or reuses it.
    if not include_unpaired:
        rows = [row for row in rows if row["provenance"].get("status") != "unpaired"]
    return sorted(rows, key=lambda row: (row["created_at"], row["_id"]))


async def live_records(runtime, operation, kind="result", scope="run", **fields):
    rows = await _candidate_rows(runtime, operation, kind, scope, False, fields)
    return await runtime.store.live_rows(rows)


async def latest_live_record(
    runtime,
    operation,
    kind="result",
    scope="run",
    include_unpaired=False,
    **fields,
):
    """Newest record of this run (or of the current task with scope="task")
    whose call survived every revert; None when there is none. `operation`
    None matches any operation; `fields` match provenance keys exactly."""
    rows = await _candidate_rows(
        runtime, operation, kind, scope, include_unpaired, fields
    )
    records = await runtime.store.live_rows(rows)
    return records[-1] if records else None


async def required_live_record(runtime, operation, kind="result", scope="run"):
    record = await latest_live_record(runtime, operation, kind, scope)
    if record is None:
        raise ValueReferenceError("missing_research_artifact", f"$.{operation}")
    return record


def captured_body(record):
    value = record["value"]
    body = result_body(value)
    envelope_without_body = body is value and "data" in value
    # Artifact records carry their own statuses ("ready"), so only a failed
    # call is refused here, not every status outside the success set.
    if (
        body is None
        or envelope_without_body
        or "error" in (value.get("status"), body.get("status"))
    ):
        raise ValueReferenceError("invalid_research_artifact", "$.output")
    return deepcopy(body)


def artifact_fields(value, keys, path):
    if not isinstance(value, dict):
        raise ValueReferenceError("invalid_research_artifact", path)
    result = {}
    for key in keys:
        if key not in value:
            raise ValueReferenceError("invalid_research_artifact", f"{path}.{key}")
        result[key] = deepcopy(value[key])
    return result


async def producer_arguments(runtime, operation, artifact):
    record = await latest_live_record(
        runtime,
        operation,
        "result",
        "task",
        tool_call_id=artifact["provenance"]["tool_call_id"],
    )
    arguments = record["provenance"].get("arguments") if record else None
    if not isinstance(arguments, dict):
        raise ValueReferenceError(
            "missing_research_artifact", f"$.{operation}.arguments"
        )
    return await runtime.references.resolve(arguments)
