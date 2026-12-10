from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

DECODED_TYPES = {
    "array": (list,),
    "object": (dict,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}
DEFINITION_PREFIXES = {"#/$defs/": "$defs", "#/definitions/": "definitions"}
# A definition may refer to itself, directly or through anyOf.
MAX_SCHEMA_HOPS = 16
UNCHANGED = object()


def _is_reference(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"$value_ref"}
        and isinstance(value["$value_ref"], str)
        and bool(value["$value_ref"])
    )


def _matches_declared_type(parsed: Any, types: set[str]) -> bool:
    if "string" in types or not types & set(DECODED_TYPES):
        return False
    if isinstance(parsed, bool) and "boolean" not in types:
        return False
    expected = tuple(cls for name in types for cls in DECODED_TYPES.get(name, ()))
    return isinstance(parsed, expected)


class _ArgumentDecoder:
    def __init__(self, root: Any):
        self.root = root if isinstance(root, dict) else {}
        self.changed: list[str] = []

    def _definition(self, target: str) -> Any:
        for prefix, key in DEFINITION_PREFIXES.items():
            definitions = self.root.get(key)
            if target.startswith(prefix) and isinstance(definitions, dict):
                return definitions.get(target[len(prefix) :])
        return None

    def _branches(self, schema: Any, hops: int = 0) -> list[dict]:
        while isinstance(schema, dict) and isinstance(schema.get("$ref"), str):
            if hops >= MAX_SCHEMA_HOPS:
                return []
            schema, hops = self._definition(schema["$ref"]), hops + 1
        if not isinstance(schema, dict) or hops >= MAX_SCHEMA_HOPS:
            return []
        branches = [schema]
        for combinator in ("anyOf", "oneOf", "allOf"):
            for option in schema.get(combinator) or []:
                branches += self._branches(option, hops + 1)
        return branches

    def _declared_types(self, schema: Any) -> set[str]:
        types = set()
        for branch in self._branches(schema):
            declared = branch.get("type")
            types |= set(declared) if isinstance(declared, list) else {declared}
        return types - {None}

    def _child(self, schema: Any, key: str, name: Any) -> Any:
        for branch in self._branches(schema):
            child = branch.get(key)
            if key == "properties" and isinstance(child, dict) and name in child:
                return child[name]
            if key == "items" and isinstance(child, dict):
                return child
        return {}

    def _parse(self, schema: Any, text: str) -> Any:
        types = self._declared_types(schema)
        holds_decoded_value = "string" not in types and types & set(DECODED_TYPES)
        if not holds_decoded_value and not text.lstrip().startswith("{"):
            return UNCHANGED
        try:
            parsed = json.loads(text)
        except ValueError:
            return UNCHANGED
        if _is_reference(parsed) or _matches_declared_type(parsed, types):
            return parsed
        return UNCHANGED

    def decode(self, schema: Any, value: Any, path: str) -> Any:
        if isinstance(value, str):
            parsed = self._parse(schema, value)
            if parsed is UNCHANGED:
                return value
            self.changed.append(path)
            value = parsed
        if isinstance(value, dict) and not _is_reference(value):
            return {
                name: self.decode(
                    self._child(schema, "properties", name), child, f"{path}.{name}"
                )
                for name, child in value.items()
            }
        if isinstance(value, list):
            items = self._child(schema, "items", None)
            return [
                self.decode(items, child, f"{path}[{index}]")
                for index, child in enumerate(value)
            ]
        return value


def decode_stringified_arguments(schema: dict, arguments: dict, tool: str = "") -> dict:
    """Return a copy in which JSON text is decoded only where the wire schema
    declares a non-string type at that position and the text parses to it, or
    where the text is a bare `{"$value_ref": …}` object; anything else stays as
    sent so schema validation reports it. Some models send arrays, integers and
    references as JSON strings at any depth.
    """
    if not isinstance(arguments, dict):
        return arguments
    decoder = _ArgumentDecoder(schema)
    decoded = decoder.decode(schema, arguments, "$")
    if decoder.changed:
        logger.info(
            "[VALUE_REF] tool=%s paths=%s — decoded JSON text sent for arguments",
            tool,
            decoder.changed,
        )
    return decoded
