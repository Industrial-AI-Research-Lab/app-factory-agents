import json
from typing import Optional

import httpx

# The LiteLLM MCP gateway decodes request bodies in 4096-byte chunks, so a UTF-8
# character split across a chunk boundary fails the whole call with HTTP 500.
# \u-escaped JSON carries the same value with ASCII bytes only.

REQUEST_TOO_LARGE_STATUS = 413


def ascii_json_body(body: bytes) -> bytes:
    if body.isascii():
        return body
    return json.dumps(json.loads(body), ensure_ascii=True).encode()


class AsciiJsonTransport(httpx.AsyncBaseTransport):
    """Every MCP client's HTTP layer: sends JSON bodies as ASCII and hands a
    server's 413 on tools/call back as a JSON-RPC error of that call."""

    def __init__(self, inner: httpx.AsyncBaseTransport):
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        content_type = request.headers.get("content-type", "")
        sent = None
        if request.method == "POST" and content_type.startswith("application/json"):
            body = await request.aread()
            sent = ascii_json_body(body)
            if sent is not body:
                headers = [
                    (name, value)
                    for name, value in request.headers.multi_items()
                    if name.lower() != "content-length"
                ]
                request = httpx.Request(
                    request.method,
                    request.url,
                    headers=headers,
                    content=sent,
                    extensions=request.extensions,
                )
        response = await self._inner.handle_async_request(request)
        if sent is not None and response.status_code == REQUEST_TOO_LARGE_STATUS:
            return await _refused_call_as_rpc_error(request, sent, response) or response
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


async def _refused_call_as_rpc_error(
    request: httpx.Request, sent: bytes, response: httpx.Response
) -> Optional[httpx.Response]:
    # The MCP SDK raises an HTTP error status inside its transport task group,
    # which cancels the waiting caller instead of failing its call. Returned as
    # the call's JSON-RPC error, the 413 reaches the caller as McpError.
    try:
        rpc = json.loads(sent)
    except ValueError:
        return None
    if not isinstance(rpc, dict) or rpc.get("method") != "tools/call" or "id" not in rpc:
        return None
    await response.aread()
    detail = response.text[:300]
    await response.aclose()
    return httpx.Response(
        200,
        json={
            "jsonrpc": "2.0",
            "id": rpc["id"],
            "error": {
                "code": -32600,
                "message": f"The server refused the request as too large (HTTP 413): {detail}",
                "data": {"http_status": REQUEST_TOO_LARGE_STATUS, "request_bytes": len(sent)},
            },
        },
        request=request,
    )


def ascii_mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
    follow_redirects: bool = True,
) -> httpx.AsyncClient:
    client = httpx.AsyncClient(
        headers=headers,
        timeout=timeout or httpx.Timeout(30.0, read=300.0),
        auth=auth,
        follow_redirects=follow_redirects,
    )
    # Passing transport= to the constructor makes httpx ignore HTTP(S)_PROXY / NO_PROXY,
    # so wrap the transports it built instead: the default one and every env proxy mount.
    client._transport = AsciiJsonTransport(client._transport)
    client._mounts = {
        pattern: None if transport is None else AsciiJsonTransport(transport)
        for pattern, transport in client._mounts.items()
    }
    return client
