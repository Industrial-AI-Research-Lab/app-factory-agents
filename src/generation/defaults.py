from __future__ import annotations

import logging
import os
from typing import Optional

from generation.registry import get_adapter

logger = logging.getLogger(__name__)

WORKFLOW_GENERATOR_DEFAULT_ENV = "WORKFLOW_GENERATOR_DEFAULT"


def read_default_generator_id() -> Optional[str]:
    raw = os.getenv(WORKFLOW_GENERATOR_DEFAULT_ENV)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def log_default_generator_at_startup() -> None:
    default_id = read_default_generator_id()
    if default_id is None:
        logger.warning(
            "[WF_GEN] %s unset or empty — requests without generator_id will fail "
            "with a configuration error (stub is not an implicit default)",
            WORKFLOW_GENERATOR_DEFAULT_ENV,
        )
        return
    if get_adapter(default_id) is None:
        logger.error(
            "[WF_GEN] %s unknown id=%s — process continues; requests without "
            "explicit generator_id will fail with a configuration error",
            WORKFLOW_GENERATOR_DEFAULT_ENV,
            default_id,
        )
        return
    logger.info("[WF_GEN] default_generator=%s", default_id)
