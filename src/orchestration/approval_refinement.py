import asyncio
import logging
from copy import deepcopy

from orchestration.approval_reviews import (
    validate_review_feedback,
    carry_review_history,
)
from orchestration.approval_records import ApprovalError, load_pending
from orchestration.approval_versions import (
    announce_version,
    commit_version,
    keep_versions,
    next_version,
    reconcile_version,
    settle_versions,
)
from orchestration.project_workflow import WorkflowUnavailableError
from orchestration.sandbox_lifecycle import project_sandbox_work
from orchestration.workflow_approval import has_reviewed_work, publish_workflow_approval
from orchestration.workflow_refine import (
    declared_writes,
    refine_path_nodes,
)

logger = logging.getLogger(__name__)


async def refine_approval(
    *,
    orchestrator,
    storage,
    message_store,
    project_id,
    approval_type,
    feedback="",
    approval_id_hint=None,
    feedback_already_persisted=False,
    interaction_response=None,
    expected_data=None,
    persist_interaction=None,
):
    if not orchestrator or not storage or not message_store:
        raise ApprovalError("Approval service unavailable", 503)
    async with project_sandbox_work(
        orchestrator, project_id
    ), orchestrator.projects.get_lock(project_id):
        project = orchestrator.active_projects.get(project_id)
        if project is None:
            project = await orchestrator.projects.load_project_to_active(
                project_id, orchestrator.agent_pool
            )
        if not project:
            raise ApprovalError("Project not found", 404)
        try:
            workflow = await orchestrator._load_workflow_definition(project)
        except WorkflowUnavailableError as exc:
            raise ApprovalError(str(exc)) from exc
        await settle_versions(message_store, orchestrator.pending_approvals, project_id)
        approval_id = approval_id_hint
        if not approval_id:
            rows = await message_store.get_pending_approvals_for_project(
                project_id, limit=100
            )
            for row in rows or []:
                if (
                    row.get("subtype") or row.get("gate_type") or row.get("type")
                ) == approval_type and row.get("run_id") == project.get("run_id"):
                    approval_id = (row.get("data") or {}).get("approval_id")
                    break
        if not approval_id:
            raise ApprovalError("Pending approval not found", 404)
        run_id = project.get("run_id")
        original = await load_pending(
            message_store, approval_id, project_id, run_id, expected_data
        )
        orchestrator.update_approval_activity(approval_id)
        old_data = original["data"]
        nodes = {node["id"]: node for node in workflow.get("nodes", [])}
        gate_id = old_data.get("gate_node_id")
        context = project["shared_context"]
        target = {}
        if nodes.get(gate_id, {}).get("type") == "approval_gate":
            engine = orchestrator.workflow_engine
            target_id = old_data.get(
                "refine_target_node_id"
            ) or engine._find_refine_target(workflow, gate_id)
            target = nodes.get(target_id, {})
        if not target:
            await _record_feedback(
                orchestrator,
                context,
                project_id,
                approval_type,
                feedback,
                feedback_already_persisted,
                approval_id,
                old_data,
            )
            if persist_interaction:
                await persist_interaction(
                    shared_context=context,
                    approval_id=approval_id,
                    approval_type=approval_type,
                    approval_data=old_data,
                    feedback=feedback,
                    interaction_response=interaction_response,
                )
            logger.warning(
                "[REFINE] project_id=%s gate=%s вЂ” generic refinement unavailable",
                project_id,
                gate_id,
            )
            return {
                "refined": False,
                "response": "Feedback recorded. This approval type cannot be refined generically.",
                "updated_data": old_data,
                "approval_id": approval_id,
                "revision": old_data.get("revision"),
            }
        try:
            writes = declared_writes(target)
            if writes:
                for node in refine_path_nodes(target, gate_id, workflow):
                    if node.get("type") == "tool":
                        writes.extend(declared_writes(node))
        except (KeyError, ValueError) as exc:
            raise ApprovalError(str(exc)) from exc
        feedback = await validate_review_feedback(
            storage, project_id, old_data, interaction_response, expected_data, feedback
        )
        transaction_keys = writes + ["hitl_feedback_history"]
        state = await context.capture_refine_state(transaction_keys)
        missing = [
            key
            for key in writes
            if not state["values"][key][0] and not state["review"][key][0]
        ]
        if missing:
            raise ApprovalError(f"Refine source output missing: {missing}")
        await _record_feedback(
            orchestrator,
            context,
            project_id,
            approval_type,
            feedback,
            feedback_already_persisted,
            approval_id,
            old_data,
        )
        writing = False
        try:
            reference = old_data.get("refine_from_approval")
            if reference is not None:
                if (
                    not isinstance(reference, dict)
                    or not reference.get("approval_id")
                    or not reference.get("gate_node_id")
                ):
                    raise ApprovalError("Malformed upstream approval reference")
                result = await publish_workflow_approval(
                    context,
                    message_store,
                    approval_id=reference["approval_id"],
                    project_id=project_id,
                    run_id=run_id,
                    gate_node_id=reference["gate_node_id"],
                )
                if result["status"] != "approved":
                    raise ApprovalError("Upstream approval unavailable", 503)
            else:
                await context.record_workflow_approval(None)
            outcome = await engine.rerun_refine_path(
                target_node=target,
                gate_node_id=gate_id,
                project_id=project_id,
                workflow_def=workflow,
                feedback=feedback,
            )
            if outcome.get("status") != "approved":
                raise ApprovalError(
                    outcome.get("feedback") or outcome.get("reason") or "Refine failed"
                )
            replacement = await engine.build_approval_data(
                workflow_def=workflow,
                gate_node_id=gate_id,
                shared_context=context,
                project_id=project_id,
                run_id=run_id,
            )
            if has_reviewed_work(old_data):
                replacement["has_work_result"] = True
            replacement["refined"] = True
            if reference is not None:
                replacement["refine_from_approval"] = deepcopy(reference)
            carry_review_history(old_data, replacement)
            if persist_interaction:
                await persist_interaction(
                    shared_context=context,
                    approval_id=approval_id,
                    approval_type=approval_type,
                    approval_data=replacement,
                    feedback=feedback,
                    interaction_response=interaction_response,
                )
            await context.record_workflow_approval(None)
            replacement["refine_state"] = await context.capture_refine_state(
                transaction_keys
            )
            successor = next_version(old_data, replacement)
            writing = True
            committed = await commit_version(message_store, original, successor)
        except BaseException as exc:
            if not writing:
                await context.restore_refine_state(state)
                raise
            committed = await reconcile_version(
                context,
                message_store,
                orchestrator.pending_approvals,
                original,
                state,
                successor["approval_id"],
            )
            if committed is None:
                raise
            if isinstance(exc, asyncio.CancelledError):
                keep_versions(orchestrator.pending_approvals, *committed)
                raise
        return await announce_version(orchestrator, run_id, approval_type, *committed)


async def _record_feedback(
    orchestrator,
    context,
    project_id,
    approval_type,
    feedback,
    already_persisted,
    approval_id,
    card,
):
    message = None
    if feedback and not already_persisted:
        message = await context.add_conversation_message(
            role="user",
            content=feedback,
            phase=approval_type or "general",
            metadata={"refine_feedback": True},
        )
    # Feedback typed in the chat already has its message's point, and a В«Review agent
    # resultВ» card gets no point at all.
    if already_persisted or card.get("delegation_gate"):
        return
    try:
        await orchestrator.snapshot_manager.checkpoint_action(
            project_id,
            run_id=context.run_id,
            action="refine",
            label="User message",
            phase=approval_type,
            input_prefill=feedback or "",
            shared_context=context,
            message=message,
            approval_id=approval_id,
            approval_data=card,
        )
    except Exception:
        logger.exception(
            "[REFINE] project_id=%s approval_id=%s вЂ” revert point not saved",
            project_id,
            approval_id,
        )
