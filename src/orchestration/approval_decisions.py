from orchestration.approval_records import ApprovalError, load_pending, sync_live
from orchestration.approval_versions import settle_versions


async def resolve_pending(
    *,
    orchestrator,
    message_store,
    project_id,
    approval_id,
    approved,
    feedback=None,
    interaction_response=None,
    expected_data=None,
    run_id=None,
    ensure_runtime=None,
    ensure_deploy=None
):
    project = orchestrator.active_projects.get(project_id) or {}

    def check_active_run():
        active = orchestrator.active_projects.get(project_id) or {}
        if active.get("run_id") != run_id:
            raise ApprovalError("Approval belongs to an inactive run")

    if run_id is None:
        run_id = project.get("run_id")
    check_active_run()
    initial = await load_pending(
        message_store, approval_id, project_id, run_id, expected_data
    )
    initial_gate = initial["data"].get("gate_node_id")
    if initial_gate is not None and (
        not isinstance(initial_gate, str) or not initial_gate.strip()
    ):
        raise ApprovalError("Approval gate identity unavailable")
    delegation = initial["data"].get("delegation_gate") is True
    if ensure_runtime and initial_gate is not None and not delegation:
        await ensure_runtime(orchestrator, project_id)
    # Refine waits for delegated results while holding the project lifecycle lock.
    lock = (
        orchestrator.approvals.get_decision_lock(approval_id)
        if delegation
        else orchestrator.projects.get_lock(project_id)
    )
    async with lock:
        check_active_run()
        if not delegation:
            await settle_versions(
                message_store, orchestrator.pending_approvals, project_id
            )
        record = await load_pending(
            message_store, approval_id, project_id, run_id, expected_data
        )
        data = record["data"]
        gate_id = data.get("gate_node_id")
        if (
            gate_id != initial_gate
            or (data.get("delegation_gate") is True) != delegation
        ):
            raise ApprovalError("Approval gate identity unavailable")
        live = sync_live(orchestrator.pending_approvals, approval_id, record)
        if approved and ensure_deploy:
            await ensure_deploy(orchestrator, project_id, approval_id, record)
        kwargs = dict(
            project_id=project_id,
            run_id=run_id,
            gate_node_id=gate_id,
            expected_data=data,
        )
        if approved:
            resolved = await orchestrator.approve(
                approval_id, feedback, interaction_response, **kwargs
            )
        else:
            resolved = await orchestrator.reject(
                approval_id,
                feedback or "Rejected by user",
                interaction_response,
                **kwargs
            )
        if resolved is False:
            raise ApprovalError("Approval changed during resolution")
        current = live["data"]
        return {
            "status": "success",
            "updated_data": current,
            "revision": current.get("revision"),
        }
