"""The follow-up scope and approval review research installs; this module is
both provider objects."""

import json

from research.collection_followup import collection_followup_scope as scope
from research.collection_followup_answer import build_followup_payload
from research.ontology_review import (
    preserve_ontology_history as carry_history,
    validate_review_feedback as validate_feedback,
)

__all__ = ["answer_message", "carry_history", "scope", "validate_feedback"]

FOLLOWUP_TASK_TYPE = "knowledge_collection_followup"


def answer_message(question, answer, scope, tool_results):
    card = scope.get("answer_card")
    if not isinstance(card, dict) or not isinstance(card.get("collection_sha256"), str):
        return None
    payload = build_followup_payload(
        question,
        answer,
        card["collection_sha256"],
        tool_results,
        scope.get("query_tools"),
    )
    if payload is None:
        return None
    return {
        "content": json.dumps(payload, ensure_ascii=False),
        "metadata": {
            "task_type": FOLLOWUP_TASK_TYPE,
            "collection_sha256": payload["collection_sha256"],
        },
    }
