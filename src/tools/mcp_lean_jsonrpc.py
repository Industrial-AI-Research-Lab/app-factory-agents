"""Lean JSON-RPC parse for MCP SDK client transports.

``mcp`` 1.16–1.30 parses client messages with ``JSONRPCMessage.model_validate_json``
(streamable-http JSON/SSE and stdio) and the SSE path builds
``f"SSE message: {message}"`` even when DEBUG is off.

It patches the streamable-http handlers to ``json.loads`` + ``model_validate`` and
lazy DEBUG logging. For stdio, ``lean_stdio_client`` refcounts a temporary class-level
``model_validate_json`` wrap so overlapping sessions keep lean parse until the last exit.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, TextIO

logger = logging.getLogger(__name__)

_installed = False
_original_json_handler = None
_original_sse_handler = None
_stdio_lean_depth = 0
_stdio_lean_previous = None


def parse_jsonrpc_message(raw: str | bytes | bytearray) -> Any:
    """Parse a JSON-RPC envelope without ``model_validate_json``."""
    from mcp.types import JSONRPCMessage

    if isinstance(raw, (bytes, bytearray)):
        payload = json.loads(raw)
    elif isinstance(raw, str):
        payload = json.loads(raw)
    else:
        raise TypeError(f"JSON-RPC message must be str or bytes, got {type(raw)!r}")
    return JSONRPCMessage.model_validate(payload)


def _streamable_logger() -> logging.Logger:
    return logging.getLogger("mcp.client.streamable_http")


async def _lean_handle_json_response(
    self: Any,
    response: Any,
    read_stream_writer: Any,
    is_initialization: bool = False,
) -> None:
    from mcp.shared.message import SessionMessage

    log = _streamable_logger()
    try:
        content = await response.aread()
        message = parse_jsonrpc_message(content)
        if is_initialization:
            self._maybe_extract_protocol_version_from_message(message)
        await read_stream_writer.send(SessionMessage(message))
    except Exception as exc:
        log.exception("Error parsing JSON response")
        await read_stream_writer.send(exc)


async def _lean_handle_sse_event(
    self: Any,
    sse: Any,
    read_stream_writer: Any,
    original_request_id: Any = None,
    resumption_callback: Any = None,
    is_initialization: bool = False,
) -> bool:
    from mcp.shared.message import SessionMessage
    from mcp.types import JSONRPCError, JSONRPCResponse

    log = _streamable_logger()
    if sse.event != "message":
        log.warning("Unknown SSE event: %s", sse.event)
        return False

    try:
        message = parse_jsonrpc_message(sse.data)
        # Never build a full message string unless DEBUG is enabled —
        # f"{message}" on large tool results spikes RSS even when the log line is discarded.
        if log.isEnabledFor(logging.DEBUG):
            log.debug(
                "SSE message: %s(id=%r)",
                type(message.root).__name__,
                getattr(message.root, "id", None),
            )

        if is_initialization:
            self._maybe_extract_protocol_version_from_message(message)

        if original_request_id is not None and isinstance(message.root, (JSONRPCResponse, JSONRPCError)):
            message.root.id = original_request_id

        await read_stream_writer.send(SessionMessage(message))

        if sse.id and resumption_callback:
            await resumption_callback(sse.id)

        return isinstance(message.root, (JSONRPCResponse, JSONRPCError))
    except Exception as exc:
        log.exception("Error parsing SSE message")
        await read_stream_writer.send(exc)
        return False


@asynccontextmanager
async def lean_stdio_client(server: Any, errlog: TextIO = sys.stderr) -> AsyncIterator[Any]:
    """SDK ``stdio_client`` with lean JSON-RPC parse for stdout lines."""
    global _stdio_lean_depth, _stdio_lean_previous
    from mcp.client.stdio import stdio_client as sdk_stdio_client
    from mcp.types import JSONRPCMessage

    def _lean_validate_json(cls: Any, json_data: str | bytes | bytearray, **_kwargs: Any) -> Any:
        return parse_jsonrpc_message(json_data)

    if _stdio_lean_depth == 0:
        _stdio_lean_previous = JSONRPCMessage.model_validate_json
        JSONRPCMessage.model_validate_json = classmethod(_lean_validate_json)  # type: ignore[method-assign]
    _stdio_lean_depth += 1
    try:
        async with sdk_stdio_client(server, errlog=errlog) as streams:
            yield streams
    finally:
        _stdio_lean_depth -= 1
        if _stdio_lean_depth == 0:
            JSONRPCMessage.model_validate_json = _stdio_lean_previous  # type: ignore[method-assign]
            _stdio_lean_previous = None


def install_lean_mcp_client_parse() -> bool:
    """Patch streamable-http parse handlers. Idempotent."""
    global _installed, _original_json_handler, _original_sse_handler
    if _installed:
        return True

    try:
        from mcp.client.streamable_http import StreamableHTTPTransport
    except ImportError:  # pragma: no cover
        logger.error("[MCP_PARSE] StreamableHTTPTransport missing — lean parse not installed")
        return False

    if not hasattr(StreamableHTTPTransport, "_handle_json_response") or not hasattr(
        StreamableHTTPTransport, "_handle_sse_event"
    ):
        logger.error(
            "[MCP_PARSE] streamable-http handlers missing — MCP SDK API changed; lean parse not installed"
        )
        return False

    _original_json_handler = StreamableHTTPTransport._handle_json_response
    _original_sse_handler = StreamableHTTPTransport._handle_sse_event
    StreamableHTTPTransport._handle_json_response = _lean_handle_json_response  # type: ignore[method-assign]
    StreamableHTTPTransport._handle_sse_event = _lean_handle_sse_event  # type: ignore[method-assign]

    _installed = True
    logger.info("[MCP_PARSE] lean streamable-http handlers installed")
    return True


def lean_mcp_client_parse_installed() -> bool:
    return _installed
