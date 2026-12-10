import uuid
from copy import deepcopy
from typing import Any, List, NamedTuple, Optional

from agents.generic_agent import GenericAgent
from agents.agent_clone import clone_agent_for_task
from orchestration.node_bindings import node_bindings
from orchestration.validators import ValidatorRunner
from schemas import ResultSchema, TaskSchema
from tools.agent_allowed_tools import DELEGATE_TO_AGENT_TOOL
from tools.value_references import ValueReferenceError

CONTEXT_WRITE_TOOL = "context_write"
# `task` starts a sub-agent the same way delegate_to_agent does.
ITEM_BLOCKED_TOOLS = frozenset({CONTEXT_WRITE_TOOL, DELEGATE_TO_AGENT_TOOL, "task"})
SCALAR_KEY_MAX_CHARS = 64

NOT_JSON_FEEDBACK = (
    "Your answer was not JSON. Reply with exactly one JSON value and no prose."
)


class ItemOutcome(NamedTuple):
    output: Any
    errors: List[str]
    # Event-safe codes: validator messages may quote the answer, codes never do.
    codes: List[str]
    feedback: Optional[str] = None
    retry: bool = True


def item_failure(error: str, code: str, retry: bool = True) -> ItemOutcome:
    feedback = f"The previous attempt failed: {error}"
    return ItemOutcome(None, [error], [code], feedback, retry)


def item_answer(block: Any) -> Any:
    # A tool-less agent returns its parsed answer as the output block itself;
    # the tool-running paths wrap the final text as {"final_output": text}.
    if isinstance(block, dict) and "final_output" in block:
        return GenericAgent._try_parse_json(block["final_output"])
    if isinstance(block, str):
        return GenericAgent._try_parse_json(block)
    return block


async def judge_item_result(result: dict, item_checks: list, item: Any) -> ItemOutcome:
    if ResultSchema.get_status(result) == "cancelled":
        return item_failure("cancelled", "cancelled", retry=False)
    if not ResultSchema.is_completed(result):
        reason = (
            result.get("reason")
            or result.get("error")
            or ResultSchema.get_status(result)
        )
        return item_failure(f"agent failed: {reason}", "agent_failed")
    output = item_answer(ResultSchema.get_output(result))
    if not isinstance(output, (dict, list)) or (
        isinstance(output, dict) and set(output) == {"raw_output"}
    ):
        return ItemOutcome(
            None, ["output is not JSON"], ["output_not_json"], NOT_JSON_FEEDBACK
        )
    verdict = await ValidatorRunner().run(
        item_checks, {"item": output, "map_item": item}
    )
    if verdict["config_errors"]:
        return ItemOutcome(
            None, verdict["config_errors"], ["item_checks_invalid"], None, False
        )
    if not verdict["passed"]:
        codes = [f"check_failed:{detail['key']}" for detail in verdict["error_details"]]
        return ItemOutcome(None, verdict["errors"], codes, verdict["feedback"])
    return ItemOutcome(output, [], [])


def bound_item_outcome(node: dict, outcome: ItemOutcome, item: Any) -> ItemOutcome:
    binding = node.get("binding")
    if outcome.errors or not binding:
        return outcome
    try:
        node_bindings(node["id"]).check_map_item(binding, outcome.output, item)
    except ValueReferenceError as error:
        detail = f": {error.detail}" if error.detail else ""
        return item_failure(f"{error}{detail}", error.code)
    return outcome


def item_key_value(node: dict, item: Any, index: int) -> Any:
    if isinstance(item, dict):
        value = item.get(node.get("item_key")) if node.get("item_key") else None
        return index if value is None else value
    if isinstance(item, int) and not isinstance(item, bool):
        return item
    # Only an id-like string names the item; free text would put content
    # into progress events.
    if (
        isinstance(item, str)
        and 0 < len(item) <= SCALAR_KEY_MAX_CHARS
        and not any(char.isspace() for char in item)
    ):
        return item
    return index


def agent_writes_context(node: dict, agent: Any) -> bool:
    allowed = getattr(agent, "_effective_allowed_tools", None)
    if allowed is None:
        allowed = getattr(agent, "allowed_tools", None) or []
    return node.get("can_delegate") is True or CONTEXT_WRITE_TOOL in allowed


def item_agent(prototype: Any) -> Any:
    agent = clone_agent_for_task(prototype)
    for name in ("allowed_tools", "_effective_allowed_tools"):
        tools = getattr(agent, name, None)
        if isinstance(tools, list):
            setattr(
                agent, name, [tool for tool in tools if tool not in ITEM_BLOCKED_TOOLS]
            )
    config = getattr(agent, "config", None)
    if isinstance(config, dict):
        agent.config = {
            **config,
            "allowed_tools": [
                tool
                for tool in config.get("allowed_tools") or []
                if tool not in ITEM_BLOCKED_TOOLS
            ],
            "allowed_delegation_targets": [],
        }
    agent.allowed_delegation_targets = []
    return agent


def build_item_task(node, project_id, run_id, metadata, batches, index, feedback):
    task = TaskSchema.create(
        task_id=f"{project_id}_{node['id']}_{index}_{uuid.uuid4().hex[:8]}",
        project_id=project_id,
        task_type=node.get("task_type") or node["id"],
        description=node.get("description") or "",
        **deepcopy(metadata),
    )
    # SharedContext has no lock: with no writes here and no context_write or
    # delegation tool on the item agent (item_agent), only the node writes.
    task[TaskSchema.WRITES] = []
    task[TaskSchema.SUPPRESS_ASSISTANT_MESSAGE] = True
    task["context"] = {
        **(task.get("context") or {}),
        "project_id": project_id,
        "run_id": run_id,
        "map_item": deepcopy(batches[index]),
        "index": index,
        "total": len(batches),
        "item_key": node.get("item_key"),
    }
    if feedback:
        task[TaskSchema.RETRY_FEEDBACK] = feedback
    return task
