"""A delegated sub-agent writes no task_attempt, so its node and time window can only come from agent.delegation.* events."""
from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable

from orchestration.semantic_trace_terminals import add_error

logger = logging.getLogger(__name__)

DELEGATION_STARTED = "agent.delegation.started"
DELEGATION_FAILED = "agent.delegation.failed"
TERMINAL_STATUS = {"agent.delegation.completed": "completed", DELEGATION_FAILED: "failed"}


def _data(row: dict) -> dict:
    return row.get("data") if isinstance(row.get("data"), dict) else {}


def _ignore(project_id: str, event: dict, reason: str) -> None:
    data = _data(event)
    logger.warning(
        "[TRACE_VIEW] project_id=%s event_id=%s event_type=%s task_id=%s parent=%s child=%s "
        "— delegation event ignored: %s",
        project_id, event.get("event_id"), event.get("event_type"), data.get("task_id"),
        data.get("parent_agent"), data.get("child_agent"), reason,
    )


def collect_delegations(events: list[dict], *, project_id: str, when: Callable[[dict], datetime],
                        order: Callable[[dict], tuple], row_correlation: Callable[[dict], str]) -> list[dict]:
    """Pair each started delegation with its first terminal event at or after the start.

    A reviewer that rejects a delegation before its sub-agent starts leaves only the failed
    event, so a failed event of a delegation with no start stands for the whole delegation.
    """
    starts: dict[tuple, dict] = {}
    terminals: dict[tuple, list[dict]] = defaultdict(list)
    for event in events:
        kind = event.get("event_type")
        if kind != DELEGATION_STARTED and kind not in TERMINAL_STATUS:
            continue
        data = _data(event)
        key = (event.get("run_id"), data.get("task_id"), data.get("parent_agent"), data.get("child_agent"))
        if not all(key[1:]):
            _ignore(project_id, event, "task_id, parent_agent and child_agent are required")
        elif kind != DELEGATION_STARTED:
            terminals[key].append(event)
        elif key in starts:
            _ignore(project_id, event, "this delegation already has a start event")
        else:
            starts[key] = event

    def delegation(key: tuple, start: dict, terminal: dict | None, *, sub_agent_started: bool) -> dict:
        return {
            "run_id": key[0], "task_id": key[1], "parent_agent": key[2], "child_agent": key[3],
            "start": start, "terminal": terminal, "started_at": when(start),
            "completed_at": when(terminal) if terminal else None,
            "status": TERMINAL_STATUS[terminal["event_type"]] if terminal else "running",
            "sort_key": order(start), "run_correlation": row_correlation(start),
            "sub_agent_started": sub_agent_started,
        }

    delegations = []
    paired: set[int] = set()
    for key, start in starts.items():
        started_at = when(start)
        terminal = next((row for row in terminals[key] if when(row) >= started_at), None)
        if terminal:
            paired.add(id(terminal))
        delegations.append(delegation(key, start, terminal, sub_agent_started=True))
    for key, rows in terminals.items():
        failures = [row for row in rows if row["event_type"] == DELEGATION_FAILED]
        if failures and key not in starts:
            paired.add(id(failures[0]))
            delegations.append(delegation(key, failures[0], failures[0], sub_agent_started=False))
        for row in rows:
            if id(row) not in paired:
                _ignore(project_id, row, "no open start of this delegation before it")
    return delegations


def _delegating_window(delegation: dict, windows: list[dict]) -> tuple[dict | None, str]:
    data = _data(delegation["start"])
    candidates = [window for window in windows
                  if window["run_id"] == delegation["run_id"] and window["agent_id"] == delegation["parent_agent"]]
    if data.get("parent_attempt_id"):
        candidates = [window for window in candidates
                      if str(data["parent_attempt_id"]) in {str(window["node_id"]), str(window.get("event_id"))}]
    if data.get("parent_task_id"):
        candidates = [window for window in candidates if str(window.get("task_id")) == str(data["parent_task_id"])]
    at = delegation["started_at"]
    containing = [window for window in candidates
                  if window["started_at"] <= at and (window["completed_at"] is None or at <= window["completed_at"])]
    if len(containing) == 1:
        return containing[0], "exact"
    preceding = [window for window in candidates if window["started_at"] <= at]
    if preceding:
        latest_start = max(window["started_at"] for window in preceding)
        nearest = [window for window in preceding if window["started_at"] == latest_start]
        if len(nearest) == 1:
            return nearest[0], "inferred"
    return None, "unresolved"


def _add_failure(graph: Any, delegation: dict, parent: str, text_for: Callable[[Any], str | None]) -> None:
    terminal = delegation["terminal"]
    terminal_data, terminal_event_id = _data(terminal), terminal.get("event_id")
    add_error(graph, parent, delegation["run_id"], str(terminal_event_id or f"{delegation['task_id']}:failed"),
              text_for(terminal_data.get("error") or terminal_data.get("status")) or "Delegation failed",
              graph.by_id[parent]["correlation"], None,
              {"source_event_ids": [terminal_event_id]} if terminal_event_id else None)


def add_delegation_branches(graph: Any, delegations: list[dict], *, attempt_windows: list[dict],
                            attempts: dict[tuple, str], run_parent: Callable[[Any, str], str],
                            combine_correlation: Callable[..., str], text_for: Callable[[Any], str | None],
                            name_for: Callable[[Any, Any], str | None], warnings: set[str]) -> dict[tuple, str]:
    """Return sub-agent node ids by (run_id, delegation id, sub-agent id), the key their LLM turns and tools carry."""
    sub_agents: dict[tuple, str] = {}
    # A delegation review (HITL) falls inside both the delegating agent's window and the
    # sub-agent's, so sub-agent windows would make its placement ambiguous: they only serve
    # delegations that a sub-agent starts itself, and never join attempt_windows.
    sub_agent_windows: list[dict] = []
    for delegation in delegations:
        run_id, task_id = delegation["run_id"], delegation["task_id"]
        parent_agent, child_agent = delegation["parent_agent"], delegation["child_agent"]
        window, basis = _delegating_window(delegation, attempt_windows + sub_agent_windows)
        if window is None:
            warnings.add("Delegation correlation unresolved")
            parent, correlation = run_parent(run_id, delegation["run_correlation"]), "unresolved"
        else:
            parent, correlation = window["node_id"], combine_correlation(delegation["run_correlation"], basis)
            if basis == "inferred":
                warnings.add("Delegation parent inferred from time")
        status, terminal = delegation["status"], delegation["terminal"]
        start_event_id = delegation["start"].get("event_id") or task_id
        start_data = _data(delegation["start"])
        a2a = start_data.get("target_kind") == "a2a"
        child_name = child_agent if a2a else name_for(child_agent, start_data.get("child_agent_name"))
        delegation_node = f"delegation:{run_id or 'project'}:{start_event_id}"
        graph.node(node_id=delegation_node, node_type="delegation", parent_id=parent, run_id=run_id,
                   title=child_name, summary="delegated",
                   details={"task_id": task_id, "parent_agent": parent_agent, "child_agent": child_agent,
                            "display_status": status},
                   correlation=correlation, sort_key=delegation["sort_key"])
        graph.edge(parent, delegation_node, "delegates", correlation)
        if not delegation["sub_agent_started"]:
            _add_failure(graph, delegation, delegation_node, text_for)
            continue
        sub_agent = attempts.get((run_id, task_id, child_agent))
        if sub_agent:
            previous_parent = graph.by_id[sub_agent]["parent_id"]
            graph.by_id[sub_agent]["parent_id"] = delegation_node
            if previous_parent:
                graph.remove_edge(previous_parent, sub_agent, "starts")
            if terminal:
                sub_agent_result = next((node["id"] for node in graph.nodes
                                         if node["parent_id"] == sub_agent and node["type"] == "result"), None)
                if sub_agent_result:
                    graph.edge(sub_agent_result, parent, "returns")
        else:
            node_prefix = "a2a-agent" if a2a else "agent"
            sub_agent = f"{node_prefix}:{run_id or 'project'}:{task_id}:{child_agent}:{start_event_id}"
            graph.node(node_id=sub_agent, node_type="agent_attempt", parent_id=delegation_node, run_id=run_id,
                       title=child_name, summary="A2A agent" if a2a else None,
                       details={"agent_id": child_agent, "agent_name": child_name,
                                "execution_kind": "a2a" if a2a else "local",
                                "display_status": status, "selection_mode": "delegation", "llm_rounds": []},
                       correlation=delegation["run_correlation"], sort_key=delegation["sort_key"])
            sub_agent_windows.append({"node_id": sub_agent, "run_id": run_id, "task_id": task_id,
                                      "agent_id": child_agent, "started_at": delegation["started_at"],
                                      "completed_at": delegation["completed_at"], "event_id": start_event_id})
        graph.edge(delegation_node, sub_agent, "starts")
        sub_agents[(run_id, task_id, child_agent)] = sub_agent
        if status == "failed":
            _add_failure(graph, delegation, sub_agent, text_for)
    return sub_agents
