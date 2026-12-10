from __future__ import annotations

from typing import List, Optional

from generation.schemas import ValidationIssue


class GenerationError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        issues: Optional[List[ValidationIssue]] = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.issues = list(issues or [])

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "issues": [i.model_dump() for i in self.issues],
        }
