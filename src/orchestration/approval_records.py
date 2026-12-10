from copy import deepcopy


class ApprovalError(Exception):
    def __init__(self, detail, status_code=409):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def validate_record(record, approval_id, project_id, run_id, gate_id=None):
    data = record.get("data") if isinstance(record, dict) else None
    if (
        not isinstance(data, dict)
        or record.get("project_id") != project_id
        or record.get("run_id") != run_id
        or data.get("approval_id") != approval_id
        or record.get("status")
        not in ("pending", "approved", "rejected", "cancelled", "superseded")
        or (gate_id is not None and data.get("gate_node_id") != gate_id)
    ):
        raise ApprovalError("Approval does not match project, run and gate", 404)
    return data


def check_revision(expected_data, data):
    if expected_data is None:
        return
    if not isinstance(expected_data, dict):
        raise ApprovalError("expected_data must be an object", 422)
    if "revision" not in expected_data:
        if "revision" in data:
            raise ApprovalError("Approval changed; reload the card")
        return
    revision = expected_data["revision"]
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        raise ApprovalError("Invalid approval revision", 422)
    stored = data.get("revision", 0)
    if (
        not isinstance(stored, int)
        or isinstance(stored, bool)
        or stored < 0
        or revision != stored
    ):
        raise ApprovalError("Approval changed; reload the card")


async def load_pending(store, approval_id, project_id, run_id, expected_data=None):
    if store is None:
        raise ApprovalError("Approval storage unavailable", 503)
    record = await store.get_approval_by_id(approval_id)
    data = validate_record(record, approval_id, project_id, run_id)
    if record.get("status") != "pending":
        raise ApprovalError("Approval is no longer pending")
    check_revision(expected_data, data)
    return deepcopy(record)


def sync_live(pending, approval_id, record):
    live = pending.setdefault(approval_id, {})
    live.update(deepcopy(record))
    return live
