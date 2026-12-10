from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import math
import os
import sys
import weakref
from typing import Any, AsyncIterator, Awaitable, Dict, Optional, Tuple, TypeVar

_TIMEOUT_ENV = "MCP_OUTPUT_SCHEMA_CHECK_TIMEOUT_SECONDS"
_DEFAULT_TIMEOUT_SECONDS = 60.0
# Kept back to kill the check and return the result before the call times out, which took under 0.35 s
# on an idle loop. When a busy loop overshoots it anyway, wait_for_tool_call still returns the result.
_CALL_DEADLINE_MARGIN_SECONDS = 1.0
_CUT_SHORT_BY_CALL = "the check did not finish before the call's own {:g} s limit"
_MAX_BYTES_ENV = "MCP_OUTPUT_SCHEMA_CHECK_MAX_BYTES"
# For one result and for all results under check at once. A check process holds its own parsed copy,
# 6-8 MiB per MB of JSON: at 50 MiB a check still fits beside a 100 MB answer in the 1.5 GiB backend
# the Helm chart gives.
_DEFAULT_MAX_BYTES = 50 * 1024 * 1024
# Each running check also takes a whole core. Two, so that one slow check never leaves the
# others without a process.
_MAX_CHECK_PROCESSES = 2
_STDERR_TAIL_CHARS = 300
_VERDICTS = ("valid", "invalid_content", "invalid_schema")

# A separate process, because a thread cannot be stopped and the `pattern` keyword runs in
# `re`, which holds the GIL for a whole match. Registry() because the server writes the
# schema, and jsonschema's default registry downloads any $ref it names with no timeout.
_CHECK_SOURCE = """
import json, sys
from jsonschema import SchemaError, ValidationError, validate
from referencing import Registry
from referencing.exceptions import Unresolvable

request = json.loads(sys.stdin.buffer.read())
try:
    validate(request["content"], request["schema"], registry=Registry())
    verdict = {"verdict": "valid"}
except ValidationError as e:
    verdict = {"verdict": "invalid_content", "detail": str(e)}
except (SchemaError, Unresolvable) as e:
    verdict = {"verdict": "invalid_schema", "detail": str(e)}
sys.stdout.buffer.write(json.dumps(verdict).encode())
"""

# An asyncio semaphore or condition belongs to the first event loop that waits on it and raises in any other.
_slots_by_loop: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)
_room_by_loop: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _BytesUnderCheck]" = (
    weakref.WeakKeyDictionary()
)
# The tools/call whose result is checked. The SDK calls the check with no way to pass it, so it travels
# in the context. wait_for's task gets a copy of the context but the same object, so an answer marked
# received there reaches wait_for_tool_call.
_tool_call: "contextvars.ContextVar[Optional[_ToolCall]]" = contextvars.ContextVar("mcp_tool_call", default=None)
_T = TypeVar("_T")


class OutputSchemaCheckSkipped(Exception):
    """No verdict came: the caller returns ``result`` unchecked, and ``reason`` says why."""

    def __init__(self, result: Any, reason: str) -> None:
        super().__init__(reason)
        self.result = result
        self.reason = reason


class _NoVerdict(Exception):
    pass


class _ToolCall:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.deadline = asyncio.get_running_loop().time() + seconds
        self.received: Any = None


class _BytesUnderCheck:
    def __init__(self) -> None:
        self._total = 0
        self._freed = asyncio.Condition()

    @contextlib.asynccontextmanager
    async def taken(self, size: int, limit: int) -> AsyncIterator[None]:
        async with self._freed:
            await self._freed.wait_for(lambda: self._total + size <= limit)
            self._total += size
        try:
            yield
        finally:
            # Before the await, so a cancellation there cannot leave these bytes counted.
            self._total -= size
            async with self._freed:
                self._freed.notify_all()


def output_schema_check_timeout_seconds() -> float:
    return _positive_from_env(_TIMEOUT_ENV, float, _DEFAULT_TIMEOUT_SECONDS)


def output_schema_check_max_bytes() -> int:
    return _positive_from_env(_MAX_BYTES_ENV, int, _DEFAULT_MAX_BYTES)


def _positive_from_env(name: str, parse: Any, default: Any) -> Any:
    try:
        value = parse(os.environ.get(name, "").strip())
    except ValueError:
        return default
    return value if 0 < value < math.inf else default


async def wait_for_tool_call(call: Awaitable[_T], seconds: float) -> _T:
    """asyncio.wait_for, except that a limit running out after the server answered raises
    OutputSchemaCheckSkipped with that answer instead of TimeoutError."""
    tool_call = _ToolCall(seconds)
    token = _tool_call.set(tool_call)
    try:
        return await asyncio.wait_for(call, timeout=seconds)
    except TimeoutError:
        if tool_call.received is None:
            raise
        raise OutputSchemaCheckSkipped(tool_call.received, _CUT_SHORT_BY_CALL.format(seconds)) from None
    finally:
        _tool_call.reset(token)


def tool_result_received(result: Any) -> None:
    tool_call = _tool_call.get()
    if tool_call is not None:
        tool_call.received = result


async def check_tool_result(name: str, result: Any, schema: Dict[str, Any]) -> None:
    """Raises RuntimeError with the MCP SDK's texts when ``result.structuredContent`` breaks
    ``schema`` or ``schema`` is unusable, and OutputSchemaCheckSkipped when no verdict came."""
    loop = asyncio.get_running_loop()
    limit = output_schema_check_timeout_seconds()
    deadline = loop.time() + limit
    call_seconds = None
    call = _tool_call.get()
    if call is not None and call.deadline - _CALL_DEADLINE_MARGIN_SECONDS < deadline:
        deadline, call_seconds = call.deadline - _CALL_DEADLINE_MARGIN_SECONDS, call.seconds
        if deadline <= loop.time():
            reason = f"the call's own {call_seconds:g} s limit left no time for the check"
            raise OutputSchemaCheckSkipped(result, reason)
    slots = _slots_by_loop.setdefault(loop, asyncio.Semaphore(_MAX_CHECK_PROCESSES))
    room = _room_by_loop.setdefault(loop, _BytesUnderCheck())
    max_bytes = output_schema_check_max_bytes()
    size = None
    has_room = False
    running = False
    try:
        # Waiting for a free process or for room counts toward the limit, so a busy backend skips
        # checks instead of queueing them past it.
        async with asyncio.timeout_at(deadline):
            request, size = _request_for_child(result.structuredContent, schema, max_bytes)
            async with room.taken(size, max_bytes):
                has_room = True
                async with slots:
                    running = True
                    verdict, detail = await _verdict_from_child(request, deadline)
    except TimeoutError:
        if call_seconds is not None:
            until = f"until the call's own {call_seconds:g} s limit"
        else:
            until = f"for the whole {limit:g} s limit"
        if running and call_seconds is not None:
            reason = _CUT_SHORT_BY_CALL.format(call_seconds)
        elif running:
            reason = f"the check did not finish within the {limit:g} s limit"
        elif has_room:
            reason = f"all {_MAX_CHECK_PROCESSES} check processes were busy {until}"
        else:
            reason = (
                f"results already under check left too little of the {max_bytes:,}-byte limit "
                f"for this {size:,}-byte one {until}"
            )
        raise OutputSchemaCheckSkipped(result, reason) from None
    except _NoVerdict as no_verdict:
        raise OutputSchemaCheckSkipped(result, str(no_verdict)) from None
    if verdict == "invalid_content":
        raise RuntimeError(f"Invalid structured content returned by tool {name}: {detail}")
    if verdict == "invalid_schema":
        raise RuntimeError(f"Invalid schema for tool {name}: {detail}")


def _request_for_child(content: Any, schema: Dict[str, Any], max_bytes: int) -> Tuple[bytes, int]:
    content_json = json.dumps(content).encode()
    if len(content_json) > max_bytes:
        raise _NoVerdict(f"the result is {len(content_json):,} bytes as JSON, over the {max_bytes:,}-byte limit")
    return b'{"schema": %b, "content": %b}' % (json.dumps(schema).encode(), content_json), len(content_json)


async def _verdict_from_child(request: bytes, deadline: float) -> Tuple[str, str]:
    # Serializing a big result holds the loop for seconds, and a process started after the deadline
    # could still be dying when the call's own timeout fires and throws the result away.
    if asyncio.get_running_loop().time() >= deadline:
        raise TimeoutError
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            _CHECK_SOURCE,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except Exception as e:
        raise _NoVerdict(f"the check process could not start: {str(e) or type(e).__name__}") from e
    try:
        stdout, stderr = await process.communicate(request)
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    verdict = _read_verdict(stdout) if process.returncode == 0 else None
    if verdict is None:
        lines = stderr.decode("utf-8", "replace").strip().splitlines()
        cause = f": {lines[-1][:_STDERR_TAIL_CHARS]}" if lines else ""
        raise _NoVerdict(f"the check process exited with code {process.returncode} and no verdict{cause}")
    return verdict


def _read_verdict(stdout: bytes) -> Optional[Tuple[str, str]]:
    try:
        answer = json.loads(stdout)
    except ValueError:
        return None
    if not isinstance(answer, dict) or answer.get("verdict") not in _VERDICTS:
        return None
    return answer["verdict"], str(answer.get("detail", ""))
