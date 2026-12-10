from copy import deepcopy
from typing import Any, Sequence

from jsonschema import Draft202012Validator


def bind_tool_constraints(tools: list, constraints: dict, allowed_ids: list) -> list:
    result = []
    for tool in tools:
        name = tool.get("function", {}).get("name")
        if name not in constraints or name not in allowed_ids:
            continue
        bound = deepcopy(tool)
        parameters = bound["function"].setdefault("parameters", {"type": "object"})
        properties = parameters.setdefault("properties", {})
        required = parameters.setdefault("required", [])
        for key, value in constraints[name].items():
            properties[key] = {**properties.get(key, {}), "const": value}
            if key not in required:
                required.append(key)
        result.append(bound)
    return result


def without_bound(constraints, bound):
    bound = bound or {}
    return {
        name: {
            key: value
            for key, value in values.items()
            if key not in bound.get(name, ())
        }
        for name, values in constraints.items()
    }


def hide_bound_arguments(tools, bound):
    if not bound:
        return tools
    result = []
    for tool in tools:
        hidden = bound.get(tool.get("function", {}).get("name"), ())
        if not hidden:
            result.append(tool)
            continue
        shown = deepcopy(tool)
        parameters = shown["function"].setdefault("parameters", {"type": "object"})
        properties = parameters.get("properties") or {}
        parameters["properties"] = {
            key: value for key, value in properties.items() if key not in hidden
        }
        if "required" in parameters:
            parameters["required"] = [
                key for key in parameters["required"] if key not in hidden
            ]
        result.append(shown)
    return result


def scoped_tool_payload(
    payload: Any,
    constraints: dict[str, dict[str, Any]],
    allowed_names: set[str],
    bound_arguments: dict[str, Sequence[str]] | None,
) -> dict | None:
    if not isinstance(payload, dict) or payload.get("tool") not in allowed_names:
        return None
    name = payload["tool"]
    args = payload.get("args", {})
    if not isinstance(args, dict):
        return None
    args = deepcopy(args)
    for key in (bound_arguments or {}).get(name, ()):
        if key in constraints[name] and key not in args:
            args[key] = deepcopy(constraints[name][key])
    for key, value in constraints[name].items():
        if key not in args or not Draft202012Validator({"const": value}).is_valid(
            args[key]
        ):
            return None
    return {**payload, "args": args}
