"""Where an A2A agent's outputs are saved: as files in the project's working folder,
and as file records at the same paths for the readers that still use records."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from integrations.a2a_artifacts import a2a_artifact_to_files, dedupe_a2a_path

logger = logging.getLogger(__name__)

_RECORDED = {"created", "updated"}


async def save_a2a_outputs(
    artifacts: List[Dict[str, Any]],
    scope: str,
    *,
    project_id: str,
    run_id: Optional[str],
    creator: Optional[Dict[str, Any]],
    container_manager: Any,
    artifact_store: Any,
) -> List[str]:
    """The paths that reached the folder or a record. Neither write depends on the other,
    and a refusal of either is logged, never raised."""
    files = _output_files(artifacts, scope)
    if not files:
        return []
    if container_manager is None:
        logger.warning(
            "[A2A_OUTPUT] project_id=%s scope=%s files=%d — no sandbox manager; "
            "the outputs are kept only as file records",
            project_id, scope, len(files),
        )
    if artifact_store is None:
        logger.warning(
            "[A2A_OUTPUT] project_id=%s scope=%s files=%d — no file store; "
            "the outputs get no file records",
            project_id, scope, len(files),
        )
    saved: List[str] = []
    in_folder = recorded = 0
    for path, content in files:
        written = container_manager is not None and await _write_to_folder(
            container_manager, project_id, path, content
        )
        stored = artifact_store is not None and await _save_record(
            artifact_store, project_id, path, content, run_id, creator
        )
        in_folder += written
        recorded += stored
        if written or stored:
            saved.append(path)
    logger.info(
        "[A2A_OUTPUT] project_id=%s scope=%s files=%d in_folder=%d recorded=%d — saved",
        project_id, scope, len(files), in_folder, recorded,
    )
    return saved


def _output_files(artifacts: List[Dict[str, Any]], scope: str) -> List[Tuple[str, str]]:
    used: set = set()
    return [
        (dedupe_a2a_path(path, used), content)
        for artifact in artifacts
        for path, content in a2a_artifact_to_files(artifact, scope)
    ]


async def _write_to_folder(manager: Any, project_id: str, path: str, content: str) -> bool:
    try:
        written = await manager.write_file_in_container(project_id, path, content, sync_to_db=False)
    except Exception as exc:
        logger.warning(
            "[A2A_OUTPUT] project_id=%s path=%s — not written to the working folder: %s",
            project_id, path, exc,
        )
        return False
    if isinstance(written, dict) and written.get("status") == "success":
        return True
    detail = (written.get("stderr") or written.get("error")) if isinstance(written, dict) else written
    logger.warning(
        "[A2A_OUTPUT] project_id=%s path=%s — the working folder refused the file: %s",
        project_id, path, detail,
    )
    return False


async def _save_record(
    store: Any,
    project_id: str,
    path: str,
    content: str,
    run_id: Optional[str],
    creator: Optional[Dict[str, Any]],
) -> bool:
    # One save_file per file, not the batch snapshot_from_artifacts: its file-type
    # allowlist omits .geojson and would drop every GeoJSON layer an agent returns.
    try:
        result = await store.save_file(project_id, path, content, run_id, creator=creator)
    except Exception as exc:
        logger.warning(
            "[A2A_OUTPUT] project_id=%s path=%s — file record not saved: %s", project_id, path, exc
        )
        return False
    if isinstance(result, dict) and result.get("status") in _RECORDED:
        return True
    reason = (result.get("reason") or result.get("status")) if isinstance(result, dict) else result
    logger.warning(
        "[A2A_OUTPUT] project_id=%s path=%s — file record not saved: %s", project_id, path, reason
    )
    return False
