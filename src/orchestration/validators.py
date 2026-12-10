"""Structural, schema, and cross-context relation checks only —
no LLM calls or semantic judgment. Feedback strings are written for the
retrying agent: they name which key failed which format expectation.
"""

from __future__ import annotations

import logging
from typing import Any, Collection, Dict, List, Optional

from .validator_feedback import bound_key, build_feedback, check_error
from .validator_id_sets import check_id_set_config, check_id_set_equals
from .validator_operators import has_inline_values, is_unary
from .validator_relations import (
    InvalidCheckConfig,
    check_relation_config,
    relation_check_error,
)
from .validator_schema_checks import (
    MISSING,
    check_json_schema,
    check_phase_output_schema,
)

logger = logging.getLogger(__name__)

# bool is deliberately its own entry: isinstance(True, int) is True in
# Python, so "number" must exclude bools explicitly (see _check_structural).
_TYPE_MAP = {
    "dict": dict,
    "array": list,
    "string": str,
    "number": (int, float),
    "bool": bool,
}


class ValidatorRunner:
    async def run(
        self,
        checks: List[Any],
        shared_context,
        *,
        extra_context: Optional[Dict[str, Any]] = None,
        bound_outputs: Collection[str] = (),
        phase_output_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """A failure inside `bound_outputs` (see `bound_key`) is not the
        model's to fix."""
        errors: List[str] = []
        error_details: List[Dict[str, Any]] = []
        config_errors: List[str] = []
        for check in checks:
            if not isinstance(check, dict):
                config_errors.append(f"Invalid check (expected object): {check!r}")
                continue
            kind = check.get("kind", "structural")
            try:
                key = check.get("key", "")
                if kind == "structural":
                    err = await self._check_structural(check, shared_context)
                elif kind == "json_schema":
                    value = await self._resolve(shared_context, key)
                    err = check_json_schema(check, value)
                elif kind == "value_relation":
                    check_relation_config(check)
                    value = await self._resolve(shared_context, key)
                    other = await self._resolve_other(
                        check, shared_context, extra_context or {}
                    )
                    err = relation_check_error(check, value, other)
                elif kind == "id_set_equals":
                    check_id_set_config(check)
                    value = await self._resolve(shared_context, key)
                    other = await self._resolve(
                        shared_context, check.get("other_key", "")
                    )
                    err = check_id_set_equals(check, value, other)
                elif kind == "phase_output_schema":
                    value = await self._resolve(shared_context, key, default=MISSING)
                    err = check_phase_output_schema(
                        check, value, phase_output_schemas or {}
                    )
                else:
                    raise InvalidCheckConfig(f"Unknown check kind: {kind}")
            except InvalidCheckConfig as e:
                config_errors.append(str(e))
                continue
            if err:
                errors.append(err["message"])
                detail = {
                    "kind": kind,
                    **{k: err.get(k) for k in ("key", "expected", "got")},
                }
                if kind == "phase_output_schema":
                    detail["source_phase_id"] = check.get("source_phase_id")
                error_details.append(detail)
        return {
            "passed": not errors and not config_errors,
            "errors": errors,
            # Same failures as `errors`, keyed for a caller that must name the
            # field and shape (the chat failure card) without parsing the strings.
            "error_details": error_details,
            "config_errors": config_errors,
            "bound_keys": [
                detail["key"]
                for detail in error_details
                if bound_key(detail["key"], bound_outputs)
            ],
            # Retry-facing text only: config errors are for the operator, not
            # something the agent can act on by revising its output.
            "feedback": build_feedback(errors, error_details, bound_outputs),
        }

    @staticmethod
    async def _resolve(shared_context, key_path: str, default: Any = None) -> Any:
        parts = [p for p in (key_path or "").split(".") if p]
        if not parts:
            return default
        # Mirror the engine's own read chain (_read_context_values): only
        # read_context_key(_async) sees custom_context, where normal phase
        # writes land — SharedContext.get() would miss every custom key.
        async_reader = getattr(shared_context, "read_context_key_async", None)
        sync_reader = getattr(shared_context, "read_context_key", None)
        if callable(async_reader):
            value = await async_reader(parts[0], default=default)
        elif callable(sync_reader):
            value = sync_reader(parts[0], default=default)
        else:
            value = shared_context.get(parts[0], default)
        for part in parts[1:]:
            if isinstance(value, dict):
                value = value.get(part, default)
            elif isinstance(value, list):
                try:
                    value = value[int(part)]
                except (ValueError, IndexError):
                    return default
            else:
                return default
        return value

    async def _check_structural(
        self, check: Dict[str, Any], shared_context
    ) -> Optional[Dict[str, Any]]:
        key = check.get("key", "")
        value = await self._resolve(shared_context, key)
        if value is None:
            return check_error(key, f"Key '{key}' is missing", got="missing")

        expected_type = check.get("type")
        if expected_type:
            py_type = _TYPE_MAP.get(expected_type)
            if py_type is None:
                raise InvalidCheckConfig(
                    f"Check on '{key}': unknown expected type '{expected_type}'"
                )
            if not isinstance(value, py_type) or (
                expected_type == "number" and isinstance(value, bool)
            ):
                return check_error(
                    key,
                    f"Key '{key}' expected type {expected_type}, got {type(value).__name__}",
                    expected=expected_type,
                    got=type(value).__name__,
                )

        if "min_length" in check:
            if not hasattr(value, "__len__") or len(value) < check["min_length"]:
                got = len(value) if hasattr(value, "__len__") else "?"
                return check_error(
                    key, f"Key '{key}' length < {check['min_length']} (got {got})"
                )
        if "max_length" in check:
            if hasattr(value, "__len__") and len(value) > check["max_length"]:
                return check_error(key, f"Key '{key}' length > {check['max_length']}")

        required_keys = check.get("required_keys") or []
        if required_keys:
            if not isinstance(value, dict):
                return check_error(
                    key,
                    f"Key '{key}' expected an object with keys {required_keys}, "
                    f"got {type(value).__name__}",
                    expected="object",
                    got=type(value).__name__,
                )
            missing = [rk for rk in required_keys if rk not in value]
            if missing:
                return check_error(
                    key, f"Key '{key}' missing required subkey(s): {', '.join(missing)}"
                )

        return None

    async def _resolve_other(
        self, check: Dict[str, Any], shared_context, extra_context: Dict[str, Any]
    ) -> Any:
        if is_unary(check.get("operator")):
            return None
        if has_inline_values(check):
            return check["values"]
        other_key = check["other_key"]
        other_value = await self._resolve(extra_context, other_key)
        other_root = next(
            (part for part in other_key.split(".") if part),
            "",
        )
        if other_value is None and other_root not in extra_context:
            other_value = await self._resolve(shared_context, other_key)
        return other_value
