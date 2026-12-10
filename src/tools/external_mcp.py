"""External MCP client (discover/call/disconnect).

Supports three transport modes:
- stdio      — Docker container via official MCP SDK
- http       — legacy JSON-RPC over HTTP POST
- streamable-http — MCP Streamable HTTP via official SDK (POST + optional SSE, not legacy GET-only SSE)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import tempfile
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError

from telemetry.tool_call_logs import include_tool_call_message_id
from utils.docker_registry import (
    docker_env_without_registry_credentials,
    platform_registry_credentials,
    transfer_platform_image,
)
from tools.mcp_ascii_transport import (
    REQUEST_TOO_LARGE_STATUS,
    ascii_json_body,
    ascii_mcp_http_client,
)
from tools.mcp_lean_jsonrpc import install_lean_mcp_client_parse, lean_stdio_client
from tools.mcp_output_schema_check import (
    OutputSchemaCheckSkipped,
    check_tool_result,
    tool_result_received,
    wait_for_tool_call,
)
from tools.mcp_result_content import assemble_result, block_dicts, split_blocks
from tools.mcp_tool_annotations import listed_annotations

logger = logging.getLogger(__name__)
logger.addFilter(include_tool_call_message_id)

install_lean_mcp_client_parse()


class _ChildProcessSchemaCheckSession(ClientSession):
    # The SDK runs this check on the event loop, where one 6 MB answer froze the whole
    # backend for ~21 s.
    async def _validate_tool_result(self, name: str, result: Any) -> None:
        # The server has answered: from here on, a call that runs out of time returns this result unchecked.
        tool_result_received(result)
        if name not in self._tool_output_schemas:
            await self.list_tools()
        if name not in self._tool_output_schemas:
            logger.warning("Tool %s not listed by server, cannot validate any structured content", name)
            return
        output_schema = self._tool_output_schemas[name]
        if output_schema is None:
            return
        if result.structuredContent is None:
            raise RuntimeError(f"Tool {name} has an output schema but did not return structured content")
        await check_tool_result(name, result, output_schema)


def docker_mcp_cgroup_parent() -> str:
    parent = os.environ.get("AppFactory_MCP_CGROUP_PARENT", "")
    if parent:
        if parent != "/docker/mcp":
            raise RuntimeError(
                "The Helm dind MCP memory budget requires cgroup /docker/mcp"
            )
        host = urlparse(os.environ.get("DOCKER_HOST", ""))
        if (
            os.environ.get("DOCKER_CONTEXT")
            or host.scheme != "tcp"
            or host.hostname not in {"localhost", "127.0.0.1", "::1"}
        ):
            raise RuntimeError(
                "The Helm dind MCP memory budget requires a loopback Docker host "
                "and no DOCKER_CONTEXT override"
            )
    return parent


_AppFactory_MCP_IMAGE_PREFIX = "AppFactory-mcp/"


class MCPDirectCommandDisabledError(ValueError):
    pass


def selects_direct_mcp_command(
    *,
    mode: str,
    endpoint: str,
    image: Optional[str],
    command: Optional[str],
) -> bool:
    if mode not in ("stdio", "auto"):
        return False
    endpoint = (endpoint or "").strip()
    image = (image or "").strip()
    if not ((command or "").strip() or (endpoint and not image)):
        return False
    return (
        mode == "stdio"
        or bool(image)
        or urlparse(endpoint).scheme not in ("http", "https")
    )


def validate_mcp_runtime_launch(
    *,
    tenant_id: str,
    server_id: str,
    mode: str,
    endpoint: str,
    image: Optional[str],
    command: Optional[str],
) -> None:
    if not selects_direct_mcp_command(
        mode=mode, endpoint=endpoint, image=image, command=command
    ):
        return
    logger.warning(
        "[EXTERNAL_MCP] [DIRECT_COMMAND_DENIED] tenant=%s server=%s mode=%s",
        tenant_id,
        server_id,
        mode,
    )
    raise MCPDirectCommandDisabledError(
        "Direct execution of external MCP commands on the backend is disabled. "
        "Use an HTTP endpoint or a Docker image."
    )


class MCPDisconnectCleanupError(RuntimeError):
    """MCP session teardown failed; tool outcome may be unknown."""


class MCPConnectRejectedError(ConnectionError):
    """A 4xx answer to the connect other than 408 or 429, which mean "try later" and stay retriable."""

    def __init__(self, server_id: str, url: str, response: httpx.Response, detail: str = "") -> None:
        self.status_code = response.status_code
        message = (
            f"external MCP server {server_id!r} rejected the connect at {url}: "
            f"HTTP {response.status_code} {response.reason_phrase}".rstrip()
        )
        super().__init__(f"{message}: {detail}" if detail else message)


class MCPConnectFailedError(ConnectionError):
    """The client's own label on a failed SDK connect, not a network signal: the retry
    classifier skips it and decides by the causes it wraps."""


_RETRIABLE_CONNECT_STATUSES = frozenset({408, 429})


def _failure_chain(exc: BaseException):
    seen: set[int] = set()
    stack: list[Optional[BaseException]] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        stack.extend(getattr(current, "exceptions", ()) or ())
        stack.append(current.__cause__ or current.__context__)


def _leaf_failures(exc: BaseException) -> tuple[BaseException, ...]:
    return tuple(getattr(exc, "exceptions", None) or (exc,))


def _rejected_connect_failure(exc: BaseException) -> Optional[httpx.HTTPStatusError]:
    for failure in _failure_chain(exc):
        if isinstance(failure, httpx.HTTPStatusError):
            status = failure.response.status_code
            if 400 <= status < 500 and status not in _RETRIABLE_CONNECT_STATUSES:
                return failure
    return None


def _try_later_connect_failure(exc: BaseException) -> Optional[BaseException]:
    for failure in _failure_chain(exc):
        if isinstance(failure, MCPConnectFailedError):
            continue
        if isinstance(failure, httpx.HTTPStatusError):
            status = failure.response.status_code
            if status >= 500 or status in _RETRIABLE_CONNECT_STATUSES:
                return failure
        elif isinstance(
            failure,
            (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError),
        ):
            return failure
        elif isinstance(failure, (ConnectionError, TimeoutError)):
            return failure
    return None


def connect_failure_is_retriable(exc: BaseException) -> bool:
    """Retry when the network or the server said "try later"; stop when anything in the
    chain said the request itself is wrong (a 4xx other than 408/429, a protocol error)."""
    if any(isinstance(failure, (McpError, MCPConnectRejectedError)) for failure in _failure_chain(exc)):
        return False
    if _rejected_connect_failure(exc) is not None:
        return False
    return _try_later_connect_failure(exc) is not None


def _answering_url(failure: BaseException, default: str) -> str:
    # The token step talks to another host than the MCP endpoint; httpx keeps that URL on
    # the error, except on a transport error raised before any request was built.
    try:
        return str(failure.request.url)
    except (AttributeError, RuntimeError):
        return default


def _reasons(cause: BaseException, *, except_for: Optional[BaseException] = None) -> str:
    return "; ".join(
        str(leaf) or type(leaf).__name__
        for leaf in _leaf_failures(cause)
        if leaf is not except_for
    )


class MCPCallTimeoutError(TimeoutError):
    """A ``tools/call`` did not answer within the server's ``timeout_seconds``.

    The caller releases the connection and surfaces a tool error with reason
    ``timeout`` (AppFactory-267). Carries the tool name, server id and timeout so the
    executor can build a machine-readable result without parsing the message.
    """

    def __init__(self, *, tool_name: str, server_id: str, timeout_seconds: float) -> None:
        self.tool_name = tool_name
        self.server_id = server_id
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"external MCP tool {tool_name!r} on server {server_id!r} did not "
            f"respond within {timeout_seconds:g}s"
        )


class MCPRequestTooLargeError(RuntimeError):
    """The server answered a ``tools/call`` with HTTP 413, so it did not run it."""

    def __init__(self, *, tool_name: str, server_id: str, request_bytes: int) -> None:
        self.tool_name = tool_name
        self.server_id = server_id
        self.request_bytes = request_bytes
        super().__init__(
            f"external MCP server {server_id!r} refused {tool_name!r} as too large "
            f"({request_bytes} bytes, HTTP {REQUEST_TOO_LARGE_STATUS})"
        )


def _refused_request_bytes(error_data: Any) -> Optional[int]:
    if isinstance(error_data, dict) and error_data.get("http_status") == REQUEST_TOO_LARGE_STATUS:
        size = error_data.get("request_bytes")
        return size if isinstance(size, int) else 0
    return None


def _call_arguments(arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    # Strip None values so optional parameters use server-side defaults
    # instead of triggering AttributeError inside MCP server implementations.
    return {k: v for k, v in (arguments or {}).items() if v is not None}


def tool_call_request_bytes(tool_name: str, arguments: Optional[Dict[str, Any]]) -> int:
    message = {
        "jsonrpc": "2.0",
        # A fresh session's first call; a long-lived session's longer id adds a
        # few bytes, which the server's own 413 still catches.
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": _call_arguments(arguments)},
    }
    return len(ascii_json_body(httpx.Request("POST", "http://mcp.invalid/", json=message).content))


async def docker_image_exists_locally(
    image: str,
    *,
    env: Optional[Dict[str, str]] = None,
) -> bool:
    """True when ``docker image inspect`` succeeds (image present on this daemon)."""
    ref = str(image or "").strip()
    if not ref:
        return False
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "image",
            "inspect",
            ref,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
        )
        await asyncio.wait_for(proc.communicate(), timeout=15)
        return proc.returncode == 0
    except asyncio.TimeoutError:
        logger.warning("[EXTERNAL_MCP] docker image inspect timed out image=%s", ref)
        return False


def stdio_docker_container_name(project_id: str, server_id: str) -> str:
    """Deterministic short Docker name for stdio+image MCP (per project + server)."""
    h = hashlib.sha256(f"{project_id}\0{server_id}".encode()).hexdigest()[:24]
    return f"synmcp{h}"


async def stdio_docker_remove_force(
    container_name: str,
    *,
    phase: str,
    log_tenant: str = "",
    log_server: str = "",
) -> None:
    """Idempotent `docker rm -f` for stdio MCP containers (may be called without ExternalMCPClient)."""
    if not container_name:
        return
    ex = 0
    err = ""
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "rm",
            "-f",
            container_name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
        ex = int(proc.returncode or 0)
        err = stderr.decode("utf-8", errors="replace").strip() if stderr else ""
    except asyncio.TimeoutError:
        logger.warning(
            "[EXTERNAL_MCP] [STDIO_DOCKER] rm timeout container=%s phase=%s ctx=%s/%s",
            container_name,
            phase,
            log_tenant,
            log_server,
        )
        try:
            if proc.returncode is None:
                proc.kill()
        except ProcessLookupError:
            pass
        return
    except FileNotFoundError:
        logger.warning(
            "[EXTERNAL_MCP] [STDIO_DOCKER] rm skipped — docker not in PATH (container=%s phase=%s)",
            container_name,
            phase,
        )
        return
    if ex == 0 or "No such container" in err:
        logger.info(
            "[EXTERNAL_MCP] [STDIO_DOCKER] rm container=%s phase=%s exit=%s ctx=%s/%s",
            container_name,
            phase,
            ex,
            log_tenant,
            log_server,
        )
        return
    logger.warning(
        "[EXTERNAL_MCP] [STDIO_DOCKER] rm failed container=%s phase=%s exit=%s ctx=%s/%s stderr=%s",
        container_name,
        phase,
        ex,
        log_tenant,
        log_server,
        err[:800],
    )


def format_mcp_user_message(exc: BaseException) -> str:
    """Flatten ExceptionGroup / TaskGroup sub-exceptions into one line for API error detail."""
    if isinstance(exc, BaseExceptionGroup):
        parts = [format_mcp_user_message(e) for e in exc.exceptions]
        return "; ".join(p for p in parts if p) or str(exc)
    return str(exc)


@dataclass
class ExternalMCPConfig:
    """Connection settings for an external MCP server."""

    server_id: str
    endpoint: str
    tenant_id: str
    timeout_seconds: float = 30.0
    mode: str = "auto"           # auto | stdio | http | streamable-http
    command: Optional[str] = None
    headers: Optional[Dict[str, str]] = None
    # Outbound auth for http / streamable-http, attached via httpx `auth=` (NOT frozen into
    # static headers) so an OAuth2 bearer refreshes and retries on 401. None for no auth and
    # for stdio (which has no HTTP layer). See tools.mcp_auth / integrations.a2a_auth.
    auth: Optional[httpx.Auth] = None
    image: Optional[str] = None          # Docker image for stdio mode
    docker_env_vars: Optional[Dict[str, str]] = None
    docker_cmd_args: Optional[List[str]] = None
    # When set, `docker run` for stdio+image uses `--name` and best-effort `docker rm -f` on disconnect.
    stdio_docker_name: Optional[str] = None


class ExternalMCPClient:
    """External MCP client with discover/call/disconnect lifecycle."""

    def __init__(self, config: ExternalMCPConfig):
        self.config = config
        self._session: Optional[ClientSession] = None
        self._exit_stack: Optional[AsyncExitStack] = None
        self._http: Optional[httpx.AsyncClient] = None
        self._request_id: int = 0
        self._mode: Optional[str] = None
        self._docker_env: Optional[Dict[str, str]] = None
        self._tmp_docker_dir: Optional[str] = None
        # Serialize connect/disconnect so concurrent call_tool / discover_tools cannot
        # race in _connect_* and overwrite _exit_stack (orphan docker stdio, leaked stacks).
        self._connect_lock = asyncio.Lock()
        # Set in _connect_stdio for docker+stdio; used for idempotent `docker rm -f` in disconnect.
        self._docker_stdio_container_name: Optional[str] = None
        # Task that opened the live MCP session — disconnect should run here (AppFactory-274 AC 2).
        self._lifecycle_task: Optional[asyncio.Task] = None

    @property
    def stdio_docker_container_name(self) -> Optional[str]:
        return self._docker_stdio_container_name

    def _cleanup_tmp_docker_dir(self) -> None:
        """Remove Docker auth tmpdir created for private-registry login (best-effort)."""
        path = self._tmp_docker_dir
        if not path:
            return
        self._tmp_docker_dir = None
        self._docker_env = None
        try:
            shutil.rmtree(path, ignore_errors=True)
            logger.info(
                "[EXTERNAL_MCP] cleaned tmp docker auth dir tenant=%s server=%s path=%s",
                self.config.tenant_id,
                self.config.server_id,
                path,
            )
        except Exception as e:
            logger.warning(
                "[EXTERNAL_MCP] tmp docker dir cleanup failed tenant=%s server=%s path=%s: %s",
                self.config.tenant_id,
                self.config.server_id,
                path,
                e,
            )

    async def _abort_connect_attempt(self) -> Optional[Exception]:
        """Returns the exception that closing the partial stack raised, or None."""
        failure: Optional[Exception] = None
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as exc:
                failure = exc
            finally:
                self._exit_stack = None
                self._session = None
        self._cleanup_tmp_docker_dir()
        return failure

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def discover_tools(self) -> List[Dict[str, Any]]:
        """Discover tools from external MCP server."""
        await self._ensure_connected()

        if self._mode in ("stdio", "streamable-http"):
            assert self._session is not None
            result = await asyncio.wait_for(
                self._session.list_tools(),
                timeout=self.config.timeout_seconds,
            )
            return [self._tool_to_dict(t) for t in result.tools]

        if self._mode == "http":
            payload = await self._http_rpc("tools/list", {})
            tools = payload.get("tools", [])
            if not isinstance(tools, list):
                return []
            return [self._http_tool_to_dict(t) for t in tools if isinstance(t, dict)]

        raise RuntimeError("External MCP client is not connected")

    async def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """``timeout_seconds`` overrides the client's own timeout for this call: a
        client kept by the managed-runtime cache was built with the startup timeout."""
        await self._ensure_connected()
        limit = timeout_seconds or self.config.timeout_seconds
        args = _call_arguments(arguments)

        if self._mode in ("stdio", "streamable-http"):
            assert self._session is not None
            # Bound the call the way discover_tools bounds list_tools. Without this the
            # await blocks until the transport's SSE idle timeout (>=300s) fires inside a
            # background task and is lost as "Task exception was never retrieved", so the
            # run hangs until a manual stop. The caller releases the connection on error.
            try:
                result = await wait_for_tool_call(self._session.call_tool(tool_name, arguments=args), limit)
            except OutputSchemaCheckSkipped as skipped:
                logger.warning(
                    "[EXTERNAL_MCP] [SCHEMA_CHECK_SKIPPED] tenant=%s server=%s tool=%s — "
                    "returning the result without its output schema check: %s",
                    self.config.tenant_id,
                    self.config.server_id,
                    tool_name,
                    skipped.reason,
                )
                return {
                    **self._normalize_stdio_result(skipped.result),
                    "output_schema_check_skipped": skipped.reason,
                }
            except asyncio.TimeoutError as exc:
                raise MCPCallTimeoutError(
                    tool_name=tool_name,
                    server_id=self.config.server_id,
                    timeout_seconds=limit,
                ) from exc
            except McpError as exc:
                refused = _refused_request_bytes(getattr(exc.error, "data", None))
                if refused is None:
                    raise
                raise MCPRequestTooLargeError(
                    tool_name=tool_name, server_id=self.config.server_id, request_bytes=refused
                ) from exc
            return self._normalize_stdio_result(result)

        if self._mode == "http":
            payload = await self._http_rpc(
                "tools/call", {"name": tool_name, "arguments": args}, timeout=timeout_seconds
            )
            return self._normalize_http_result(payload)

        raise RuntimeError("External MCP client is not connected")

    def peek_stdio_docker_name(self) -> Optional[str]:
        """Container name for deferred rm (set after stdio+image connect, cleared on disconnect)."""
        name = getattr(self, "_docker_stdio_container_name", None)
        if name:
            return name
        config = getattr(self, "config", None)
        if config is None:
            return None
        return getattr(config, "stdio_docker_name", None) or None

    async def disconnect(self, *, remove_stdio_docker: bool = True) -> Optional[str]:
        """Disconnect and release session resources.

        By default also best-effort ``docker rm -f`` for named stdio runtimes.
        Pass ``remove_stdio_docker=False`` to close anyio/http only and return the
        container name so the caller can schedule rm off the probe task (health
        ``background_cleanup``).
        """
        docker_name = self._docker_stdio_container_name
        mode_before = self._mode
        owner = self._lifecycle_task
        current = asyncio.current_task()
        if owner is not None and current is not owner:
            owner_name = owner.get_name() if hasattr(owner, "get_name") else str(owner)
            current_name = current.get_name() if current and hasattr(current, "get_name") else str(current)
            logger.warning(
                "[EXTERNAL_MCP] [LIFECYCLE] disconnect task mismatch tenant=%s server=%s "
                "owner=%s current=%s",
                self.config.tenant_id,
                self.config.server_id,
                owner_name,
                current_name,
            )
        logger.info(
            "[EXTERNAL_MCP] [DISCONNECT] start tenant=%s server=%s mode=%s stdio_docker_name=%s "
            "remove_stdio_docker=%s",
            self.config.tenant_id,
            self.config.server_id,
            mode_before,
            docker_name,
            remove_stdio_docker,
        )
        aclose_exc: Optional[BaseException] = None
        deferred_docker: Optional[str] = None
        async with self._connect_lock:
            if self._http is not None:
                try:
                    await self._http.aclose()
                    logger.info(
                        "[EXTERNAL_MCP] [DISCONNECT] http client closed tenant=%s server=%s",
                        self.config.tenant_id,
                        self.config.server_id,
                    )
                except Exception as e:
                    aclose_exc = e
                    logger.warning(
                        "[EXTERNAL_MCP] [DISCONNECT] http aclose failed tenant=%s server=%s: %s",
                        self.config.tenant_id,
                        self.config.server_id,
                        e,
                    )
                finally:
                    self._http = None

            if self._exit_stack is not None:
                try:
                    await self._exit_stack.aclose()
                    logger.info(
                        "[EXTERNAL_MCP] [DISCONNECT] stdio/stream exit_stack closed tenant=%s server=%s",
                        self.config.tenant_id,
                        self.config.server_id,
                    )
                except Exception as e:
                    aclose_exc = e
                    logger.warning(
                        "[EXTERNAL_MCP] [DISCONNECT] exit_stack aclose failed tenant=%s server=%s: %s",
                        self.config.tenant_id,
                        self.config.server_id,
                        e,
                    )
                finally:
                    self._exit_stack = None
                    self._session = None

            if docker_name:
                if remove_stdio_docker:
                    await stdio_docker_remove_force(
                        docker_name,
                        phase="after_aclose" if aclose_exc is None else "after_aclose_error",
                        log_tenant=self.config.tenant_id,
                        log_server=self.config.server_id,
                    )
                else:
                    deferred_docker = docker_name

            self._docker_stdio_container_name = None
            self._mode = None
            self._lifecycle_task = None
            self._cleanup_tmp_docker_dir()

        if aclose_exc is not None:
            logger.warning(
                "[EXTERNAL_MCP] [DISCONNECT] done tenant=%s server=%s — completed with aclose error (see above)",
                self.config.tenant_id,
                self.config.server_id,
            )
            raise MCPDisconnectCleanupError(
                f"MCP session cleanup failed for server {self.config.server_id!r}"
            ) from aclose_exc
        else:
            logger.info(
                "[EXTERNAL_MCP] [DISCONNECT] done tenant=%s server=%s mode=disconnected deferred_docker=%s",
                self.config.tenant_id,
                self.config.server_id,
                deferred_docker,
            )
        return deferred_docker

    # ------------------------------------------------------------------
    # Connection internals
    # ------------------------------------------------------------------

    async def _ensure_connected(self) -> None:
        if self._mode is not None:
            return
        async with self._connect_lock:
            if self._mode is not None:
                return
            mode = self._resolve_mode(self.config.mode, self.config.endpoint)
            try:
                if mode == "stdio":
                    await self._connect_stdio()
                elif mode == "streamable-http":
                    await self._connect_streamable_http()
                elif mode == "http":
                    await self._connect_http()
                else:
                    raise ValueError(f"Unsupported external MCP mode: {mode}")
            except asyncio.CancelledError as e:
                # The SDK connects inside an anyio task group: a failed child cancels this task
                # and the real error surfaces only when the stack closes, which also undoes
                # those cancels. A cancel still pending after that is a Stop and must propagate.
                failure = await self._abort_connect_attempt()
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                leaves = _leaf_failures(failure or e)
                logger.error(
                    "[EXTERNAL_MCP] [CONNECT_FAIL] transport=%s tenant=%s server=%s endpoint=%s "
                    "phase=task_group errors=%s",
                    mode,
                    self.config.tenant_id,
                    self.config.server_id,
                    self.config.endpoint,
                    "; ".join(f"{type(x).__name__}: {str(x)[:300]}" for x in leaves),
                    exc_info=failure,
                )
                raise self._connect_error(failure or e) from (failure or e)
            except Exception as e:
                if _rejected_connect_failure(e) is None:
                    raise
                raise self._connect_error(e) from e
            self._lifecycle_task = asyncio.current_task()

    def _connect_error(self, cause: BaseException) -> ConnectionError:
        rejected = _rejected_connect_failure(cause)
        if rejected is not None:
            return MCPConnectRejectedError(
                self.config.server_id,
                _answering_url(rejected, self.config.endpoint),
                rejected.response,
                _reasons(cause, except_for=rejected),
            )
        if connect_failure_is_retriable(cause):
            signal = _try_later_connect_failure(cause)
            message = (
                f"external MCP server {self.config.server_id!r} is unreachable at "
                f"{_answering_url(signal, self.config.endpoint)}"
            )
            reasons = _reasons(cause, except_for=signal)
            return MCPConnectFailedError(f"{message}: {reasons}" if reasons else message)
        return MCPConnectFailedError(
            f"external MCP server {self.config.server_id!r} connect failed at "
            f"{self.config.endpoint}: {_reasons(cause)}"
        )

    async def _connect_stdio(self) -> None:
        image = (self.config.image or "").strip()
        validate_mcp_runtime_launch(
            tenant_id=self.config.tenant_id,
            server_id=self.config.server_id,
            mode="stdio",
            endpoint=self.config.endpoint,
            image=image,
            command=self.config.command,
        )
        if not image:
            raise ValueError("stdio MCP requires a Docker image")

        cgroup_parent = docker_mcp_cgroup_parent()
        self._docker_stdio_container_name = (self.config.stdio_docker_name or "").strip() or None
        if self._docker_stdio_container_name:
            await stdio_docker_remove_force(
                self._docker_stdio_container_name,
                phase="stale_before_run",
                log_tenant=self.config.tenant_id,
                log_server=self.config.server_id,
            )
        args = ["run", "--rm", "-i", "--pull=never"]
        if cgroup_parent:
            args += ["--cgroup-parent", cgroup_parent]
        if self._docker_stdio_container_name:
            args += ["--name", self._docker_stdio_container_name, "--label", "AppFactory.mcp.stdio=1"]
        for k, v in (self.config.docker_env_vars or {}).items():
            args += ["-e", f"{k}={v}"]
        local_image = await self._docker_preflight(image)
        args.extend(["--", local_image])
        if self.config.docker_cmd_args:
            args += self.config.docker_cmd_args

        logger.info(
            "[EXTERNAL_MCP] [STDIO_DOCKER] run tenant=%s server=%s image=%s container_name=%s",
            self.config.tenant_id,
            self.config.server_id,
            image,
            self._docker_stdio_container_name or "(unnamed)",
        )

        self._exit_stack = AsyncExitStack()
        server_params = StdioServerParameters(
            command="docker",
            args=args,
            env=self._docker_env,
        )
        try:
            read, write = await self._exit_stack.enter_async_context(lean_stdio_client(server_params))
            self._session = await self._exit_stack.enter_async_context(_ChildProcessSchemaCheckSession(read, write))
            await asyncio.wait_for(self._session.initialize(), timeout=self.config.timeout_seconds)
        except FileNotFoundError as exc:
            logger.error(
                "[EXTERNAL_MCP] tenant=%s server=%s stdio executable missing: %s",
                self.config.tenant_id,
                self.config.server_id,
                exc,
            )
            await self._abort_connect_attempt()
            raise RuntimeError(
                "stdio MCP: Docker CLI недоступен процессу API (нет в PATH или нет сокета)."
            ) from exc
        except Exception as exc:
            logger.error(
                "[EXTERNAL_MCP] [CONNECT_FAIL] transport=stdio tenant=%s server=%s "
                "phase=session_init exc_type=%s errno=%s msg=%s",
                self.config.tenant_id,
                self.config.server_id,
                type(exc).__name__,
                getattr(exc, "errno", None),
                str(exc)[:800],
                exc_info=True,
            )
            await self._abort_connect_attempt()
            raise

        self._mode = "stdio"
        logger.info(
            "[EXTERNAL_MCP] tenant=%s server=%s mode=stdio connected",
            self.config.tenant_id,
            self.config.server_id,
        )

    async def _connect_streamable_http(self) -> None:
        """Connect via MCP Streamable HTTP (SDK streamablehttp_client: POST + optional SSE).

        Public hosts such as mcp.context7.com expect this transport, not legacy GET-only ``sse_client``.
        """
        if not self.config.endpoint:
            raise ValueError("streamable-http mode requires an endpoint URL")

        timeout = float(self.config.timeout_seconds)
        sse_read_timeout = float(max(timeout, 300.0))

        logger.info(
            "[EXTERNAL_MCP] tenant=%s server=%s streamable-http url=%s timeout=%s sse_read=%s",
            self.config.tenant_id,
            self.config.server_id,
            self.config.endpoint,
            timeout,
            sse_read_timeout,
        )

        hdr = self.config.headers
        headers_arg = hdr if hdr else None
        self._exit_stack = AsyncExitStack()
        try:
            read, write, _get_session_id = await self._exit_stack.enter_async_context(
                streamablehttp_client(
                    self.config.endpoint,
                    headers=headers_arg,
                    timeout=timeout,
                    sse_read_timeout=sse_read_timeout,
                    auth=self.config.auth,
                    httpx_client_factory=ascii_mcp_http_client,
                )
            )
            self._session = await self._exit_stack.enter_async_context(_ChildProcessSchemaCheckSession(read, write))
            await asyncio.wait_for(self._session.initialize(), timeout=timeout)
        except Exception as exc:
            logger.error(
                "[EXTERNAL_MCP] [CONNECT_FAIL] transport=streamable-http tenant=%s server=%s "
                "url=%s timeout=%s exc_type=%s errno=%s msg=%s",
                self.config.tenant_id,
                self.config.server_id,
                self.config.endpoint,
                timeout,
                type(exc).__name__,
                getattr(exc, "errno", None),
                str(exc)[:800],
                exc_info=True,
            )
            raise

        self._mode = "streamable-http"
        logger.info(
            "[EXTERNAL_MCP] tenant=%s server=%s mode=streamable-http connected",
            self.config.tenant_id,
            self.config.server_id,
        )

    async def _connect_http(self) -> None:
        """Connect via legacy JSON-RPC over HTTP POST."""
        # The endpoint guard checks only the URL the tenant saved; a followed redirect
        # would carry the tenant's headers to any host the server names.
        self._http = ascii_mcp_http_client(
            headers=self.config.headers or {},
            timeout=httpx.Timeout(self.config.timeout_seconds),
            auth=self.config.auth,
            follow_redirects=False,
        )
        try:
            await self._http_rpc(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "AppFactory-external-mcp", "version": "0.1.0"},
                },
            )
        except Exception as exc:
            logger.error(
                "[EXTERNAL_MCP] [CONNECT_FAIL] transport=http tenant=%s server=%s "
                "endpoint=%s exc_type=%s msg=%s",
                self.config.tenant_id,
                self.config.server_id,
                self.config.endpoint,
                type(exc).__name__,
                str(exc)[:800],
                exc_info=True,
            )
            try:
                await self._http.aclose()
            except Exception:
                pass
            self._http = None
            raise

        self._mode = "http"
        logger.info(
            "[EXTERNAL_MCP] tenant=%s server=%s mode=http connected",
            self.config.tenant_id,
            self.config.server_id,
        )

    # ------------------------------------------------------------------
    # Docker helpers
    # ------------------------------------------------------------------

    async def _docker_preflight(self, image: str) -> str:
        docker_env = {**os.environ, **docker_env_without_registry_credentials()}
        try:
            proc = await asyncio.create_subprocess_exec(
                "docker", "info",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env=docker_env,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=10)
            if proc.returncode != 0:
                msg = stderr.decode(errors="replace").strip()
                logger.error("[EXTERNAL_MCP] docker info failed (rc=%s): %s", proc.returncode, msg)
                raise RuntimeError(f"Docker daemon not accessible: {msg}")
            logger.info("[EXTERNAL_MCP] docker info ok")
        except asyncio.TimeoutError:
            raise RuntimeError("Docker daemon timed out (docker info)")

        self._tmp_docker_dir = tempfile.mkdtemp(prefix="AppFactory-docker-")
        docker_env["DOCKER_CONFIG"] = self._tmp_docker_dir

        try:
            # An empty config would make Docker auto-select the host credential helper.
            (Path(self._tmp_docker_dir) / "config.json").write_text(
                '{"auths":{"unused.invalid":{}}}', encoding="utf-8"
            )
            local_image = await self._docker_preflight_inner(image, docker_env)
            self._docker_env = docker_env
            return local_image
        except BaseException:
            self._cleanup_tmp_docker_dir()
            raise

    async def _docker_preflight_inner(
        self,
        image: str,
        docker_env: Dict[str, str],
    ) -> str:
        if await docker_image_exists_locally(image, env=docker_env):
            logger.info(
                "[EXTERNAL_MCP] image %s present locally — skipping pull",
                image,
            )
            return image

        credentials = platform_registry_credentials(image)
        if credentials:
            result = await transfer_platform_image(
                "pull", image, credentials, timeout=120, env=docker_env
            )
            local_image = result["stdout"].strip()
            if result["exit_code"] != 0 or not local_image:
                logger.error("[EXTERNAL_MCP] authenticated docker pull failed image=%s", image)
                raise RuntimeError(result["stderr"].strip() or "Authenticated registry pull failed")
            logger.info("[EXTERNAL_MCP] authenticated docker pull image=%s ok", image)
            return local_image

        if image.startswith(_AppFactory_MCP_IMAGE_PREFIX):
            logger.warning(
                "[EXTERNAL_MCP] AppFactory-mcp image %s not found locally before pull",
                image,
            )

        try:
            proc = await asyncio.create_subprocess_exec(
                "docker", "pull", "--", image,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env=docker_env,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
            stderr_text = stderr.decode(errors="replace").strip()
            if proc.returncode != 0:
                logger.error(
                    "[EXTERNAL_MCP] docker pull %s failed (rc=%s): %s",
                    image, proc.returncode, stderr_text,
                )
                raise RuntimeError(f"docker pull {image} failed: {stderr_text}")
            logger.info("[EXTERNAL_MCP] docker pull %s ok", image)
            return image
        except asyncio.TimeoutError:
            raise RuntimeError(f"docker pull {image} timed out")

    # ------------------------------------------------------------------
    # HTTP JSON-RPC helpers
    # ------------------------------------------------------------------

    async def _http_rpc(
        self, method: str, params: Dict[str, Any], *, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        if self._http is None:
            raise RuntimeError("HTTP client is not initialized")

        self._request_id += 1
        req = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params,
        }
        try:
            per_call = {} if timeout is None else {"timeout": timeout}
            response = await self._http.post(self.config.endpoint, json=req, **per_call)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body_preview = ""
            try:
                body_preview = (exc.response.text or "")[:600]
            except Exception:
                body_preview = ""
            logger.error(
                "[EXTERNAL_MCP] [HTTP_RPC] tenant=%s server=%s method=%s endpoint=%s "
                "status=%s body_preview=%s",
                self.config.tenant_id,
                self.config.server_id,
                method,
                self.config.endpoint,
                exc.response.status_code if exc.response else None,
                body_preview.replace("\n", " ")[:600],
            )
            raise RuntimeError(
                f"MCP HTTP {method}: status {exc.response.status_code if exc.response else '?'}"
            ) from exc
        except httpx.RequestError as exc:
            logger.error(
                "[EXTERNAL_MCP] [HTTP_RPC] tenant=%s server=%s method=%s endpoint=%s "
                "exc_type=%s msg=%s",
                self.config.tenant_id,
                self.config.server_id,
                method,
                self.config.endpoint,
                type(exc).__name__,
                str(exc)[:600],
            )
            raise RuntimeError(f"MCP HTTP {method}: request failed ({type(exc).__name__})") from exc

        data = response.json()
        if not isinstance(data, dict):
            logger.error(
                "[EXTERNAL_MCP] [HTTP_RPC] tenant=%s server=%s method=%s — non-object JSON body",
                self.config.tenant_id,
                self.config.server_id,
                method,
            )
            raise RuntimeError("Invalid JSON-RPC response format")
        if "error" in data:
            err = data.get("error")
            logger.error(
                "[EXTERNAL_MCP] [HTTP_RPC] tenant=%s server=%s method=%s endpoint=%s mcp_rpc_error=%s",
                self.config.tenant_id,
                self.config.server_id,
                method,
                self.config.endpoint,
                repr(err)[:800],
            )
            refused = _refused_request_bytes(err.get("data") if isinstance(err, dict) else None)
            if refused is not None and method == "tools/call":
                raise MCPRequestTooLargeError(
                    tool_name=str(params.get("name")),
                    server_id=self.config.server_id,
                    request_bytes=refused,
                )
            raise RuntimeError(f"MCP RPC error: {err}")
        result = data.get("result", {})
        if not isinstance(result, dict):
            return {}
        return result

    # ------------------------------------------------------------------
    # Mode resolution
    # ------------------------------------------------------------------

    def _resolve_mode(self, mode: str, endpoint: str) -> str:
        if mode in ("stdio", "http", "streamable-http"):
            return mode
        if (self.config.image or "").strip():
            return "stdio"
        if urlparse(endpoint).scheme in ("http", "https"):
            return "http"
        return "stdio"

    # ------------------------------------------------------------------
    # Result normalisation helpers
    # ------------------------------------------------------------------

    def _tool_to_dict(self, tool: Any) -> Dict[str, Any]:
        schema = getattr(tool, "inputSchema", None)
        return self._with_annotations(
            {
                "name": getattr(tool, "name", ""),
                "description": getattr(tool, "description", "") or "",
                "schema": schema if isinstance(schema, dict) else None,
                "mcp_server": self.config.server_id,
            },
            getattr(tool, "annotations", None),
        )

    def _http_tool_to_dict(self, tool: Dict[str, Any]) -> Dict[str, Any]:
        schema = tool.get("inputSchema")
        return self._with_annotations(
            {
                "name": tool.get("name", ""),
                "description": tool.get("description", "") or "",
                "schema": schema if isinstance(schema, dict) else None,
                "mcp_server": self.config.server_id,
            },
            tool.get("annotations"),
        )

    @staticmethod
    def _with_annotations(tool: Dict[str, Any], annotations: Any) -> Dict[str, Any]:
        hints = listed_annotations(annotations)
        if hints:
            tool["annotations"] = hints
        return tool

    def _normalized_tool_status(self, raw: Any, text: str = "") -> Dict[str, Any]:
        if isinstance(raw, dict):
            is_error = raw.get("isError") is True or raw.get("is_error") is True
        else:
            is_error = (
                getattr(raw, "isError", False) is True
                or getattr(raw, "is_error", False) is True
            )
        if not is_error:
            return {"status": "success"}
        message = text.strip() or "MCP tool returned isError=true"
        return {"status": "error", "isError": True, "error": message}

    def _normalize_stdio_result(self, result: Any) -> Dict[str, Any]:
        texts, files, links = split_blocks(block_dicts(getattr(result, "content", None)))
        status = self._normalized_tool_status(result, "\n".join(texts))
        structured = getattr(result, "structuredContent", None)
        return assemble_result(status, texts, files, links, structured)

    def _normalize_http_result(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        texts, files, links = split_blocks(block_dicts(payload.get("content")))
        if not texts and isinstance(payload.get("text"), str):
            texts = [payload["text"]]
        status = self._normalized_tool_status(payload, "\n".join(texts))
        structured = payload.get("structuredContent")
        return assemble_result(status, texts, files, links, structured)
