from __future__ import annotations

import json
import re
from typing import Any, Optional
from urllib.parse import urlparse

PROBE_RESULT_MAX_CHARS = 12000
PROBE_RUNTIME_PREFIX = "img-probe--"
PROBE_RUNTIME_SUFFIX = "-img-probe"
DEFAULT_PORT = 8080
DEFAULT_PATH = "/mcp"
STARTUP_TIMEOUT = 30
DENIED_ACTION = "MCP image probe"
_FAILED_TOOL_STATUS = frozenset({"error", "failed"})
_SYNTHETIC_IS_ERROR_TEXT = "MCP tool returned isError=true"

_MISSING_KEY_NAME_PATTERNS = (
    re.compile(
        r"environment\s+variable\s+['\"]?([A-Za-z_][A-Za-z0-9_]*)",
        re.IGNORECASE,
    ),
    re.compile(r"KeyError:\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", re.IGNORECASE),
    re.compile(
        r"os\.environ\[['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\]",
        re.IGNORECASE,
    ),
    re.compile(r"getenv\(['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\)", re.IGNORECASE),
)
_MISSING_KEY_HINT = re.compile(
    r"environment\s+variable|os\.environ|getenv|KeyError|missing\s+env|unset\s+env",
    re.IGNORECASE,
)
_SCHEMA_RE = re.compile(
    r"(inputSchema|required\s+propert|schema\s+validation|invalid\s+arguments|"
    r"validation\s+error|missing\s+required)",
    re.IGNORECASE,
)


def probe_runtime_server_id(package_server_id: str) -> str:
    base = str(package_server_id or "").strip()
    if base.startswith(PROBE_RUNTIME_PREFIX):
        return base
    if base.endswith(PROBE_RUNTIME_SUFFIX):
        base = base[: -len(PROBE_RUNTIME_SUFFIX)]
    return f"{PROBE_RUNTIME_PREFIX}{base}"


def refusal(refusal_category: str, message: str, **extra: Any) -> dict:
    out = {"status": "error", "error": message, "refusal_category": refusal_category}
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def probe_error(
    error_class: str,
    message: str,
    *,
    truncated: bool = False,
    env_name: Optional[str] = None,
    **extra: Any,
) -> dict:
    out = {
        "status": "error",
        "error": message,
        "error_class": error_class,
        "truncated": truncated,
    }
    if env_name:
        out["env_name"] = env_name
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def probe_ok(result: Any, *, truncated: bool, **extra: Any) -> dict:
    out = {"status": "success", "result": result, "truncated": truncated}
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def normalize_probe_mode(mode: Any) -> tuple[Optional[str], Optional[dict]]:
    raw = str(mode or "").strip().lower()
    if raw == "http":
        raw = "streamable-http"
    if raw != "streamable-http":
        return None, refusal(
            "validation",
            "mode must be streamable-http (http alias accepted); stdio is not supported for probe v1",
        )
    return raw, None


def normalize_port(container_port: Any) -> tuple[Optional[int], Optional[dict]]:
    if container_port is None or container_port == "":
        return DEFAULT_PORT, None
    try:
        port = int(container_port)
    except (TypeError, ValueError):
        return None, refusal("validation", "container_port must be an integer")
    if not 1 <= port <= 65535:
        return None, refusal("validation", "container_port must be between 1 and 65535")
    return port, None


def normalize_endpoint_path(path: Any) -> tuple[Optional[str], Optional[dict]]:
    raw = str(path if path is not None else DEFAULT_PATH).strip() or DEFAULT_PATH
    if not raw.startswith("/"):
        raw = f"/{raw}"
    if ".." in raw.split("/") or not re.match(r"^/[a-zA-Z0-9_./-]*$", raw):
        return None, refusal("validation", "endpoint_path must be a safe URL path")
    return raw, None


def clamp_timeout(raw: Any, ceiling: int) -> tuple[Optional[float], Optional[dict]]:
    if raw is None or raw == "":
        return float(ceiling), None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None, refusal("validation", "timeout_seconds must be an integer")
    if value < 1:
        return None, refusal("validation", "timeout_seconds must be >= 1")
    return float(min(value, ceiling)), None


def truncate_value(value: Any) -> tuple[Any, bool]:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(value)
    if len(text) <= PROBE_RESULT_MAX_CHARS:
        return value, False
    return text[:PROBE_RESULT_MAX_CHARS], True


def tool_names(tools: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(tools, list):
        return names
    for tool in tools:
        if isinstance(tool, dict):
            name = tool.get("name")
        else:
            name = getattr(tool, "name", None)
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
    return names


def tool_declares_read_only(tools: Any, tool_name: str) -> bool:
    want = str(tool_name or "").strip()
    if not want or not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if str(tool.get("name") or "").strip() != want:
            continue
        annotations = tool.get("annotations")
        return isinstance(annotations, dict) and annotations.get("readOnlyHint") is True
    return False


def reports_tool_failure(payload: Any) -> bool:
    return isinstance(payload, dict) and (
        str(payload.get("status") or "").lower() in _FAILED_TOOL_STATUS
        or payload.get("isError") is True
        or payload.get("is_error") is True
    )


def _structured_reason_fields(data: dict) -> bool:
    for key in ("error", "message", "text"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return False


def failure_payload(raw: Any) -> Optional[dict]:
    if not isinstance(raw, dict):
        return None
    data = raw.get("data") if isinstance(raw.get("data"), dict) else None
    top_fails = reports_tool_failure(raw)
    data_fails = reports_tool_failure(data)
    if top_fails:
        top_msg = str(raw.get("error") or "").strip()
        synthetic = not top_msg or top_msg == _SYNTHETIC_IS_ERROR_TEXT
        # Protocol isError already failed; nested status is optional when the
        # top text is only the client's synthetic placeholder.
        if synthetic and data is not None and (data_fails or _structured_reason_fields(data)):
            return data
        return raw
    if data_fails:
        return data
    return None


def error_text(payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("error", "message", "text"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val
        try:
            return json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(payload)
    return str(payload or "")


def classify_probe_failure(payload: Any) -> tuple[str, Optional[str]]:
    text = error_text(payload)
    for pattern in _MISSING_KEY_NAME_PATTERNS:
        match = pattern.search(text)
        if match:
            return "missing_key", match.group(1)
    if _MISSING_KEY_HINT.search(text):
        return "missing_key", None
    if _SCHEMA_RE.search(text):
        return "schema_violation", None
    return "exception", None


def runtime_mismatch(runtime, *, image: str, mode: str, port: int, endpoint_path: str) -> bool:
    if str(runtime.image) != str(image):
        return True
    if str(runtime.mode) != str(mode):
        return True
    if int(runtime.container_port) != int(port):
        return True
    endpoint = str(getattr(runtime, "endpoint", "") or "")
    return urlparse(endpoint).path != endpoint_path


async def image_digest_changed(manager, runtime, image: str) -> bool:
    resolve = getattr(manager, "resolve_image_id", None)
    if not callable(resolve):
        return False
    try:
        want = await resolve(image)
        have = getattr(runtime, "image_id", None)
        if have is None:
            resolve_c = getattr(manager, "resolve_container_image_id", None)
            if callable(resolve_c):
                have = await resolve_c(getattr(runtime, "container_name", None))
    except Exception:
        # Inspect unknown must not report "unchanged" and keep a stale probe runtime.
        return True
    if not want or not have:
        return False
    return want != have
