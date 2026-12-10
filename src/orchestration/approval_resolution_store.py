import asyncio
from copy import deepcopy

from orchestration.approval_records import ApprovalError, validate_record


async def resolve_record(store, approval_id, status, resolution, live, guard):
    try:
        return await store.resolve_approval_by_approval_id(
            approval_id, status, resolution, **guard
        )
    except BaseException as exc:
        try:
            row = await store.get_approval_by_id(approval_id)
            data = validate_record(
                row,
                approval_id,
                guard["project_id"],
                guard["run_id"],
                guard["gate_node_id"],
            )
        except Exception as read_error:
            raise ApprovalError(
                "Approval decision outcome unknown", 503
            ) from read_error
        expected = deepcopy(guard["expected_data"])
        if resolution:
            expected["resolution"] = resolution
        if row.get("status") == status and data == expected:
            live.update(deepcopy(row))
            if isinstance(exc, asyncio.CancelledError):
                raise
            return row
        if row.get("status") != "pending" or data != guard["expected_data"]:
            live.update(deepcopy(row))
            raise ApprovalError("Approval changed during resolution") from exc
        raise
