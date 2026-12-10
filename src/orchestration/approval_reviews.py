import logging
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)


class ApprovalReview(Protocol):
    async def validate_feedback(
        self,
        storage: Any,
        project_id: str,
        approval_data: dict,
        interaction_response: Optional[dict],
        expected_data: Optional[dict],
        feedback: str,
    ) -> str:
        ...

    def carry_history(self, previous: dict, current: dict) -> None:
        ...


_review: Optional[ApprovalReview] = None


def install_approval_review(review: Optional[ApprovalReview]) -> None:
    global _review
    _review = review


async def validate_review_feedback(
    storage: Any,
    project_id: str,
    approval_data: dict,
    interaction_response: Optional[dict],
    expected_data: Optional[dict],
    feedback: str,
) -> str:
    if _review is None:
        logger.info(
            "[APPROVAL] project_id=%s — no approval review installed; feedback passes through as typed",
            project_id,
        )
        return feedback
    return await _review.validate_feedback(
        storage,
        project_id,
        approval_data,
        interaction_response,
        expected_data,
        feedback,
    )


def carry_review_history(previous: dict, current: dict) -> None:
    if _review is not None:
        _review.carry_history(previous, current)
