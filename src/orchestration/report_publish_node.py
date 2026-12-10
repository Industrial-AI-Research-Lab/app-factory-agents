"""Deploy-node branch that serves a rendered HTML report attachment as its own app.

The node always completes: every outcome, including failure, lands in the
``report_deployment`` context key so a publish problem never fails the run.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional, Tuple

from deploy.static_html_deploy import (
    STATIC_HTML_NAMESPACE,
    deploy_static_html,
    prod_deploy_enabled,
    static_html_service_name,
)
from storage.attachment_bytes import AttachmentReadError, read_attachment_bytes

logger = logging.getLogger(__name__)

REPORT_DEPLOYMENT_KEY = "report_deployment"
REPORT_HTML_MAX_BYTES = 50 * 1024 * 1024


class ReportPublishError(Exception):
    pass


async def _html_reference(
    shared_context, html_from: str
) -> Tuple[Optional[str], Optional[str]]:
    parts = html_from.split(".")
    value = await shared_context.read_context_key_async(parts[0])
    holder: Any = None
    for part in parts[1:]:
        holder = value if isinstance(value, dict) else {}
        value = holder.get(part)
    attachment_id = value.strip() if isinstance(value, str) and value.strip() else None
    sha256 = holder.get("sha256") if isinstance(holder, dict) else None
    return attachment_id, sha256 if isinstance(sha256, str) else None


async def _approval_status(engine, node: dict, project: dict, project_id: str) -> str:
    rehydrated_id = engine._consume_rehydration_marker(project, node["id"], project_id)
    if project.get("approval_mode", "human") != "human":
        return "approved"
    approval_id = rehydrated_id or await engine.approvals.request_approval(
        project_id,
        "deploy",
        {
            "gate_node_id": node["id"],
            "gate_label": node.get("label") or node["id"],
            "deploy_slug": static_html_service_name(project_id),
            "target_namespace": STATIC_HTML_NAMESPACE,
            "deploy_mode": "prod",
        },
        run_id=project.get("run_id"),
    )
    approval = await engine.approvals.wait_for_approval(approval_id)
    return (approval or {}).get("status") or "timeout"


_READ_FAILURES = {
    "storage_not_configured": "object storage is not configured",
    "not_found": "report attachment {id} not found in this project",
    "empty": "report attachment {id} has no stored content",
    "too_large": f"report attachment {{id}} exceeds {REPORT_HTML_MAX_BYTES} bytes",
}


async def _load_html(
    storage, tenant_id: Optional[str], project_id: str, attachment_id: str
) -> bytes:
    try:
        return await read_attachment_bytes(
            storage,
            tenant_id=tenant_id,
            project_id=project_id,
            attachment_id=attachment_id,
            max_bytes=REPORT_HTML_MAX_BYTES,
        )
    except AttachmentReadError as exc:
        raise ReportPublishError(
            _READ_FAILURES[exc.reason].format(id=attachment_id)
        ) from exc


async def _publish(
    engine, node: dict, project: dict, project_id: str, attachment_id: Optional[str]
) -> Dict[str, Any]:
    if not prod_deploy_enabled():
        logger.warning(
            "[DEPLOY] project_id=%s node=%s — prod deploy disabled, report not published",
            project_id,
            node["id"],
        )
        return {"status": "skipped", "error": "prod deploy disabled"}
    if not attachment_id:
        raise ReportPublishError(f"no report attachment id at '{node['html_from']}'")
    status = await _approval_status(engine, node, project, project_id)
    if status in ("timeout", "rejected"):
        logger.warning(
            "[DEPLOY] project_id=%s node=%s approval=%s — report not published",
            project_id,
            node["id"],
            status,
        )
        return {"status": "skipped", "error": f"deploy {status}"}
    html = await _load_html(
        engine.orch.storage, project.get("tenant_id"), project_id, attachment_id
    )
    return await deploy_static_html(
        project_id=project_id,
        shared_context=project["shared_context"],
        event_emitter=engine.event_emitter,
        html=html,
    )


async def run_report_publish_node(engine, node: dict, project_id: str) -> dict:
    project = engine._get_project(project_id)
    shared_context = project["shared_context"]
    record: Dict[str, Any] = {
        "status": "failed",
        "url": None,
        "deployment_id": None,
        "attachment_id": None,
        "sha256": None,
        "error": None,
    }
    try:
        record["attachment_id"], record["sha256"] = await _html_reference(
            shared_context, str(node["html_from"])
        )
        outcome = await _publish(
            engine, node, project, project_id, record["attachment_id"]
        )
    except ReportPublishError as exc:
        outcome = {"status": "failed", "error": str(exc)}
    except Exception as exc:
        logger.exception(
            "[DEPLOY] project_id=%s node=%s — report publish crashed",
            project_id,
            node["id"],
        )
        outcome = {"status": "failed", "error": f"report publish failed: {exc}"}
    for field in ("status", "url", "deployment_id", "error"):
        record[field] = outcome.get(field)

    logger.info(
        "[DEPLOY] project_id=%s node=%s status=%s url=%s attachment_id=%s error=%s — report publish finished",
        project_id,
        node["id"],
        record["status"],
        record["url"],
        record["attachment_id"],
        record["error"],
    )
    try:
        await shared_context.write_context_key(REPORT_DEPLOYMENT_KEY, record)
        if record["status"] != "skipped":
            card = {
                "deploy_status": record["status"],
                "url": record["url"],
                "error": record["error"],
            }
            await shared_context.add_conversation_message(
                role="assistant",
                content=json.dumps(card),
                phase="deploy",
                metadata={"node_id": node["id"]},
            )
    except Exception:
        logger.exception(
            "[DEPLOY] project_id=%s node=%s — report publish result not saved",
            project_id,
            node["id"],
        )
    return {"status": "completed", "project_id": project_id, "deploy": record["status"]}
