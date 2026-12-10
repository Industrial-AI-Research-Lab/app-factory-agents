import logging
import uuid
from copy import deepcopy

from orchestration.approval_records import ApprovalError, sync_live, validate_record
from schemas import ApprovalSchema, ApprovalStatus, EventSchema

logger = logging.getLogger(__name__)

UNKNOWN_OUTCOME = "Refine outcome unknown; authoritative reload required"


def version_number(data):
    number = (data or {}).get("version")
    valid = isinstance(number, int) and not isinstance(number, bool) and number >= 1
    return number if valid else 1


def next_version(previous, data):
    return {
        **deepcopy(data),
        "approval_id": str(uuid.uuid4()),
        "supersedes_approval_id": previous["approval_id"],
        "version": version_number(previous) + 1,
    }


def keep_versions(live, retired, successor):
    sync_live(live, successor["data"]["approval_id"], successor)
    sync_live(live, retired["data"]["approval_id"], retired)


async def commit_version(store, original, successor):
    # Add the new card before marking the old one replaced: if the process dies
    # in between, both stay open with the context already matching the new card,
    # and settle_versions marks the old one later. Marking it makes the refine final.
    data = original["data"]
    appended = await store.append_approval(
        project_id=original["project_id"],
        subtype=original.get("subtype"),
        data=successor,
        run_id=original.get("run_id"),
        content=original.get("content"),
    )
    retired = await store.supersede_approval_by_approval_id(
        data["approval_id"],
        successor["approval_id"],
        version_number(data),
        project_id=original["project_id"],
        run_id=original.get("run_id"),
        gate_node_id=data["gate_node_id"],
        expected_data=data,
    )
    if retired is None:
        raise ApprovalError("Approval changed during refine")
    return retired, appended


async def reconcile_version(context, store, live, original, state, successor_id):
    """Returns (replaced card, new card) when the refine committed, or None after
    undoing one that did not; raises 503 when neither can be proven."""
    data = original["data"]
    approval_id = data["approval_id"]
    project_id = original["project_id"]
    try:
        row = await store.get_approval_by_id(approval_id)
        current = validate_record(
            row, approval_id, project_id, original.get("run_id"), data["gate_node_id"]
        )
    except Exception as exc:
        raise ApprovalError(UNKNOWN_OUTCOME, 503) from exc
    status = row.get("status")
    link = current.get("superseded_by_approval_id")
    if status == ApprovalStatus.SUPERSEDED and link == successor_id:
        return row, await _read(store, successor_id)
    if status == ApprovalStatus.PENDING and current == data:
        await _drop(store, project_id, successor_id)
        await context.restore_refine_state(state)
    elif status != ApprovalStatus.PENDING and _reviewed(current) == _reviewed(data):
        await context.restore_refine_state(state)
        await _drop(store, project_id, successor_id)
    else:
        if status == ApprovalStatus.SUPERSEDED and link:
            current = (await _read(store, link))["data"]
        snapshot = current.get("refine_state")
        if (
            not isinstance(snapshot, dict)
            or set(snapshot.get("values", {})) != set(state["values"])
            or snapshot.get("workflow_approval") is not None
        ):
            raise ApprovalError("Winning refine context cannot be proven", 503)
        await context.restore_refine_state(deepcopy(snapshot))
        await _drop(store, project_id, successor_id)
    sync_live(live, approval_id, row)
    return None


async def announce_version(orchestrator, run_id, approval_type, retired, successor):
    keep_versions(orchestrator.pending_approvals, retired, successor)
    project_id = successor["project_id"]
    previous_id = retired["data"]["approval_id"]
    data = successor["data"]
    approval_id = data["approval_id"]
    gate_type = successor.get("subtype") or approval_type
    emit = orchestrator.event_emitter.emit
    await emit(
        EventSchema.APPROVAL_GIVEN,
        run_id,
        {
            "approval_id": previous_id,
            "status": ApprovalStatus.SUPERSEDED.value,
            "project_id": project_id,
            "gate_type": gate_type,
            "superseded_by_approval_id": approval_id,
        },
    )
    await emit(
        EventSchema.APPROVAL_REQUESTED,
        run_id,
        {
            "approval_id": approval_id,
            "project_id": project_id,
            "run_id": run_id,
            "gate_type": gate_type,
            "data": data,
        },
    )
    logger.info(
        "[REFINE] project_id=%s approval_id=%s supersedes=%s version=%s — new card version",
        project_id,
        approval_id,
        previous_id,
        data.get("version"),
    )
    return {
        "refined": True,
        "response": "Refined",
        "updated_data": data,
        "approval_id": approval_id,
        "version": data.get("version"),
    }


async def settle_versions(store, live, project_id):
    """Finishes or removes versions a crashed refine left open; never raises."""
    try:
        rows = await store.get_pending_approvals_for_project(project_id, limit=100)
    except Exception as exc:
        logger.error(
            "[REFINE] project_id=%s — reading open cards failed: %s", project_id, exc
        )
        return
    for row in rows or []:
        previous_id = (row.get("data") or {}).get("supersedes_approval_id")
        if not isinstance(previous_id, str) or not previous_id:
            continue
        try:
            await _settle(store, live, project_id, row, previous_id)
        except Exception as exc:
            logger.error(
                "[REFINE] project_id=%s previous=%s — settling a card version failed: %s",
                project_id,
                previous_id,
                exc,
            )


async def _settle(store, live, project_id, row, previous_id):
    data = row["data"]
    approval_id = data.get("approval_id")
    previous = await store.get_approval_by_id(previous_id)
    try:
        previous_data = validate_record(
            previous, previous_id, project_id, row.get("run_id"), data.get("gate_node_id")
        )
    except ApprovalError:
        logger.warning(
            "[REFINE] project_id=%s approval_id=%s previous=%s — previous version unavailable; left as is",
            project_id,
            approval_id,
            previous_id,
        )
        return
    status = previous.get("status")
    if status == ApprovalStatus.PENDING:
        retired = await store.supersede_approval_by_approval_id(
            previous_id,
            approval_id,
            version_number(previous_data),
            project_id=project_id,
            run_id=row.get("run_id"),
            gate_node_id=data.get("gate_node_id"),
            expected_data=previous_data,
        )
        if retired is not None:
            keep_versions(live, retired, row)
            logger.info(
                "[REFINE] project_id=%s approval_id=%s previous=%s — interrupted refine finished",
                project_id,
                approval_id,
                previous_id,
            )
        return
    linked = previous_data.get("superseded_by_approval_id") == approval_id
    if status == ApprovalStatus.SUPERSEDED and linked:
        # A refine whose write landed but whose answer was "outcome unknown" never
        # updated memory, and the waiting gate reads only memory.
        if previous_id in live and ApprovalSchema.is_pending(live[previous_id]):
            keep_versions(live, previous, row)
            logger.info(
                "[REFINE] project_id=%s approval_id=%s previous=%s — previous version still open in memory; synced",
                project_id,
                approval_id,
                previous_id,
            )
        return
    await store.delete_message_in_project(project_id, row["id"])
    live.pop(approval_id, None)
    logger.warning(
        "[REFINE] project_id=%s approval_id=%s previous=%s status=%s — orphan version removed",
        project_id,
        approval_id,
        previous_id,
        status,
    )


def _reviewed(data):
    return {key: value for key, value in data.items() if key != "resolution"}


async def _read(store, approval_id):
    try:
        row = await store.get_approval_by_id(approval_id)
    except Exception as exc:
        raise ApprovalError(UNKNOWN_OUTCOME, 503) from exc
    if not isinstance(row, dict) or not isinstance(row.get("data"), dict):
        raise ApprovalError(UNKNOWN_OUTCOME, 503)
    return row


async def _drop(store, project_id, approval_id):
    try:
        row = await store.get_approval_by_id(approval_id)
        if row is not None:
            await store.delete_message_in_project(project_id, row["id"])
    except Exception as exc:
        raise ApprovalError(UNKNOWN_OUTCOME, 503) from exc
