"""Re-run of a gate's upstream work node after a reviewer's refinement.

The refine target is the nearest phase, execution, deploy or map node behind
the gate (`WorkflowEngine._find_refine_target`). Between it and the gate the
workflow may hold validators, tool nodes and other gates: the walk repeats the
validators and the tool nodes (both deterministic and re-entry safe) and passes
through gates without asking for a new approval. Every key the walk rewrites is
snapshotted before it runs, so a failure anywhere on the path restores all of
them, not only the target's.
"""
from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from typing import Any, Dict, List, Optional

from orchestration.map_node_progress import MapProgress
from orchestration.validator_bindings import validator_bound_outputs
from orchestration.workflow_next_step import (
    APPROVED,
    find_conditioned_edge,
    find_default_edge,
)

logger = logging.getLogger(__name__)

MISSING = object()


def declared_writes(node):
    writes = node.get("writes")
    if writes is None:
        return []
    if not isinstance(writes, list) or any(
        not isinstance(key, str) or not key.strip() for key in writes
    ):
        raise ValueError("Refine requires a complete phase write contract")
    return list(dict.fromkeys(key.strip() for key in writes))


def refine_path_nodes(target, gate_id, workflow):
    nodes = {node["id"]: node for node in workflow["nodes"]}
    edges = workflow.get("edges", [])
    current = find_default_edge(target["id"], edges)
    visited = {target["id"]}
    path = []
    while current != gate_id:
        if current in visited or current not in nodes:
            raise ValueError("Refine path does not reach its gate")
        visited.add(current)
        node = nodes[current]
        if node.get("type") not in {"validator", "tool", "approval_gate"}:
            raise ValueError("Unsupported node on refine path")
        path.append(node)
        current = _next_on_refine_path(node, edges)
    if (
        nodes.get(gate_id, {}).get("type") != "approval_gate"
        or target.get("type") not in {"phase", "map", "execution", "deploy"}
    ):
        raise ValueError("Refine requires a phase and approval gate")
    return path


def _next_on_refine_path(node, edges):
    if node["type"] != "tool":
        approved = find_conditioned_edge(node["id"], APPROVED, edges)
        if approved is not None:
            return approved
    return find_default_edge(node["id"], edges)


async def rerun_refine_path(
    engine,
    *,
    target_node: dict,
    gate_node_id: str,
    project_id: str,
    workflow_def: dict,
    feedback: Optional[str] = None,
) -> dict:
    try:
        writes = declared_writes(target_node)
    except ValueError:
        return {
            "status": "failed",
            "reason": "refine_target_missing_write_contract",
            "node_id": target_node.get("id"),
        }
    if not writes:
        result = await engine._execute_node(
            target_node, project_id, workflow_def, prev_result=None, reject_feedback=feedback
        )
        return result if engine._is_failure(result) else {"status": "approved"}
    try:
        previous_state = await engine._read_context_values(project_id, writes)
    except Exception as exc:
        logger.exception(
            "[REFINE] project_id=%s node_id=%s - failed to capture output state",
            project_id,
            target_node.get("id"),
        )
        return {"status": "failed", "reason": "refine_snapshot_failed", "error": str(exc)}
    missing = _missing_keys(previous_state)
    if missing:
        return {
            "status": "failed",
            "reason": "refine_source_output_missing",
            "missing": missing,
        }
    previous_output = (
        previous_state[writes[0]] if len(writes) == 1 else deepcopy(previous_state)
    )

    try:
        if target_node.get("type") == "map":
            await forget_map_progress(engine, project_id, target_node["id"])
        result = await engine._execute_node(
            target_node,
            project_id,
            workflow_def,
            prev_result=None,
            reject_feedback=feedback,
        )
        if engine._is_failure(result):
            return await _rollback(engine, target_node, project_id, previous_state, result)
        failure = await _walk_to_gate(
            engine,
            target_node,
            gate_node_id,
            project_id,
            workflow_def,
            result,
            previous_state,
            previous_output,
        )
        if failure is not None:
            return await _rollback(engine, target_node, project_id, previous_state, failure)
        return {
            "status": "approved",
            "phase_result": result,
            "previous_state": deepcopy(previous_state),
        }
    except asyncio.CancelledError:
        try:
            await restore_refine_state(engine, target_node, project_id, previous_state)
        except Exception:
            logger.exception(
                "[REFINE] project_id=%s node_id=%s - rollback failed after cancellation",
                project_id,
                target_node.get("id"),
            )
        raise
    except Exception as exc:
        logger.exception(
            "[REFINE] project_id=%s node_id=%s - refine execution failed",
            project_id,
            target_node.get("id"),
        )
        return await _rollback(
            engine,
            target_node,
            project_id,
            previous_state,
            {"status": "failed", "reason": "refine_execution_exception", "error": str(exc)},
        )


async def _walk_to_gate(
    engine,
    target_node: dict,
    gate_node_id: str,
    project_id: str,
    workflow_def: dict,
    target_result: dict,
    previous_state: Dict[str, Any],
    previous_output: Any,
) -> Optional[dict]:
    """Re-run the nodes between the target and the gate; the first failure
    is returned, None once the gate is reached. A tool's key joins
    `previous_state` before the tool runs, so the caller's rollback covers it."""
    nodes = {node["id"]: node for node in workflow_def.get("nodes", [])}
    edges = workflow_def.get("edges", [])
    current_id = target_node["id"]
    visited = {current_id}
    last_result = target_result
    next_id = find_default_edge(current_id, edges)
    while next_id != gate_node_id:
        if not next_id or next_id in visited:
            return {"status": "failed", "reason": "refine_path_invalid", "node_id": current_id}
        visited.add(next_id)
        node = nodes.get(next_id)
        node_type = (node or {}).get("type")
        if node_type == "validator":
            outcome = await engine._run_validator_node(
                node,
                project_id,
                workflow_def,
                additional_checks=node.get("refine_checks") or [],
                extra_context={"refine_previous": previous_output},
                bound_outputs=validator_bound_outputs(node["id"], workflow_def),
            )
            if outcome.get("status") != "approved":
                return outcome
        elif node_type == "tool":
            snapshot = await engine._read_context_values(
                project_id, declared_writes(node)
            )
            missing = _missing_keys(snapshot)
            if missing:
                return {
                    "status": "failed",
                    "reason": "refine_source_output_missing",
                    "missing": missing,
                }
            previous_state.update(snapshot)
            last_result = await engine._execute_node(
                node, project_id, workflow_def, prev_result=last_result
            )
            if engine._is_failure(last_result):
                return last_result
        elif node_type != "approval_gate":
            return {
                "status": "failed",
                "reason": "refine_path_unsupported_node",
                "node_id": next_id,
            }
        current_id = next_id
        next_id = _next_on_refine_path(node, edges)
    return None


def _missing_keys(state: Dict[str, Any]) -> List[str]:
    return [key for key, value in state.items() if value is MISSING]


async def forget_map_progress(engine, project_id: str, node_id: str) -> None:
    run_id = engine._get_project(project_id).get("run_id")
    await MapProgress(engine.orch.storage, run_id, node_id).clear()


async def _rollback(
    engine, target_node: dict, project_id: str, previous_state: Dict[str, Any], result: dict
) -> dict:
    try:
        await restore_refine_state(engine, target_node, project_id, previous_state)
    except Exception as exc:
        logger.exception(
            "[REFINE] project_id=%s node_id=%s - output rollback failed",
            project_id,
            target_node.get("id"),
        )
        return {
            "status": "failed",
            "reason": "refine_rollback_failed",
            "error": str(exc),
            "cause": result,
        }
    return result


async def restore_refine_state(
    engine, target_node: dict, project_id: str, previous_state: Dict[str, Any]
) -> None:
    await _restore_values(engine, target_node, project_id, previous_state)
    if target_node.get("type") == "map":
        # The discarded run's items must not be reused by the next entry.
        await forget_map_progress(engine, project_id, target_node["id"])


async def _restore_values(
    engine, target_node: dict, project_id: str, previous_state: Dict[str, Any]
) -> None:
    shared_context = engine._get_project(project_id)["shared_context"]
    for key in declared_writes(target_node):
        if key not in previous_state or previous_state[key] is MISSING:
            raise ValueError(f"Missing rollback value for context key '{key}'")
    restore_values = {
        key: deepcopy(value) for key, value in previous_state.items() if value is not MISSING
    }
    exact_restorer = getattr(shared_context, "restore_context_keys_exact", None)
    if asyncio.iscoroutinefunction(exact_restorer):
        await exact_restorer(restore_values)
        return

    failed = []
    for key, value in restore_values.items():
        try:
            await shared_context.write_context_key(key, value)
        except Exception:
            failed.append(key)
            logger.exception(
                "[REFINE] project_id=%s node_id=%s key=%s - context key restore failed",
                project_id,
                target_node.get("id"),
                key,
            )
    if failed:
        raise RuntimeError(f"Failed to restore context keys: {', '.join(failed)}")


def refine_state_from_approval(
    target_node: dict, approval_data: dict, fallback_state: Dict[str, Any]
) -> Dict[str, Any]:
    writes = declared_writes(target_node)
    snapshot = approval_data.get("context_snapshot") or {}
    custom = snapshot.get("custom") if isinstance(snapshot, dict) else {}
    output = (approval_data.get("agent_result") or {}).get("output", MISSING)
    restored = {}
    for key in writes:
        if isinstance(snapshot, dict) and key in snapshot:
            restored[key] = deepcopy(snapshot[key])
        elif isinstance(custom, dict) and key in custom:
            restored[key] = deepcopy(custom[key])
        elif len(writes) == 1 and output is not MISSING:
            restored[key] = deepcopy(output)
        elif isinstance(output, dict) and key in output:
            restored[key] = deepcopy(output[key])
        elif key in fallback_state:
            restored[key] = deepcopy(fallback_state[key])
    return restored
