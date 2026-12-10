"""render_report arguments AppFactory fills from the saved analysis or news result."""

from copy import deepcopy
from typing import Any

from research.context_access import as_object, read_context
from schemas import TaskSchema

REPORT_CONTENT_TYPES = {
    "txt": "text/plain",
    "json": "application/json",
    "csv": "text/csv",
    "html": "text/html",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "xml": "application/xml",
}
REPORT_DATA_SOURCES = {
    "knowledge_render_report": "analysis_result",
    "news_broad_render_report": "web_final_result",
}
# Only this template renders publication cards and discovery rounds.
REPORT_TEMPLATES = {"news_broad_render_report": ("news", "1.3.0")}


def _report_task_type(agent: Any, operation: str) -> str | None:
    task = getattr(agent, "current_task", None)
    if operation != "render_report" or not isinstance(task, dict):
        return None
    return TaskSchema.get_type(task)


def report_data_source(agent: Any, operation: str) -> str | None:
    return REPORT_DATA_SOURCES.get(_report_task_type(agent, operation))


async def bind_report_data(agent: Any, arguments: dict) -> None:
    key = report_data_source(agent, "render_report")
    if key is None:
        return
    template = REPORT_TEMPLATES.get(_report_task_type(agent, "render_report"))
    if template is not None:
        arguments["template_id"], arguments["template_version"] = template
    saved = as_object(await read_context(agent, key), f"$.{key}")
    arguments["report_data"] = deepcopy(
        as_object(saved.get("report_data"), f"$.{key}.report_data")
    )
    if key == "analysis_result":
        ontology = await read_context(agent, "ontology_result")
        manifest = ontology.get("manifest") if isinstance(ontology, dict) else None
        arguments["report_data"]["sources"] = [
            {"source_id": item["attachment_id"], "filename": item["filename"]}
            for item in manifest or []
            if isinstance(item, dict)
            and isinstance(item.get("attachment_id"), str)
            and isinstance(item.get("filename"), str)
        ]
    # The renderer compares this with its own digest of report_data; agents
    # tended to pass the canonical result checksum and every render failed.
    arguments["expected_result_sha256"] = None
    # The renderer requires the bare media type that attachment_presign_put
    # signed; agents add "; charset=utf-8" and the whole request is rejected.
    for output in arguments.get("outputs") or []:
        if isinstance(output, dict) and output.get("format") in REPORT_CONTENT_TYPES:
            output["content_type"] = REPORT_CONTENT_TYPES[output["format"]]
