from typing import Any

from sandbox.session import structured_session_unavailable_error
from sandbox.s3_transfer import (
    SandboxS3SessionUnavailableError,
    SandboxS3SizeError,
    SandboxS3TimeoutError,
    SandboxS3TransferError,
    SandboxS3UnavailableError,
)


def expected_object_size(head: Any, recorded_size: Any) -> int | None:
    content_length = head.get("ContentLength") if isinstance(head, dict) else None
    for size in (content_length, recorded_size):
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            return size
    return None


def sandbox_provision_lock_error(
    name: str, container: dict[str, Any] | None, *, project_id: str | None
) -> dict[str, Any] | None:
    if not container or container.get("status") != "unavailable":
        return None
    return structured_session_unavailable_error(
        tool_id=name, project_id=project_id, detail=container.get("error") or "unavailable"
    )


def sandbox_download_error(
    name: str, error: SandboxS3TransferError, *, project_id: str | None = None
) -> dict[str, Any]:
    if isinstance(error, SandboxS3SessionUnavailableError):
        return structured_session_unavailable_error(
            tool_id=name, project_id=project_id, detail=str(error)
        )

    error_type = "unavailable"
    if isinstance(error, SandboxS3TimeoutError):
        detail = "sandbox download timed out"
        error_type = "timeout"
    elif isinstance(error, SandboxS3SizeError):
        if error.actual == 0:
            detail = "sandbox download wrote no bytes"
        else:
            detail = f"incomplete download — {error.actual} of {error.expected} bytes"
    elif isinstance(error, SandboxS3UnavailableError):
        detail = "sandbox unavailable"
    else:
        detail = "could not transfer the file to the sandbox"
    return {"status": "error", "error": f"{name}: {detail}", "error_type": error_type}
