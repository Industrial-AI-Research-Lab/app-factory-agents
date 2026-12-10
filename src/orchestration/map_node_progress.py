import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def item_digest(item: Any) -> str:
    text = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MapProgress:
    """Completed entries of one map node, kept on the run document so a node
    re-entered after a restart or its own failure runs only the items left.
    An entry counts only while its item is unchanged: an upstream re-run may
    reorder or replace the list the indexes point into."""

    def __init__(self, storage, run_id, node_id):
        self.storage = storage
        self.run_id = run_id
        self.node_id = node_id
        self._lock = asyncio.Lock()
        if not run_id:
            logger.warning(
                "[MAP] node_id=%s run_id=None — progress is neither saved nor read;"
                " a re-entry runs every item",
                node_id,
            )

    async def completed(self, batches: List[Any]) -> Dict[int, dict]:
        if not self.run_id:
            return {}
        try:
            saved = await self.storage.load_map_progress(self.run_id, self.node_id)
        except Exception as error:
            logger.warning(
                "[MAP] run_id=%s node_id=%s — progress unreadable, running every item: %s",
                self.run_id,
                self.node_id,
                error,
            )
            return {}
        return {
            index: record["entry"]
            for index, record in saved.items()
            if 0 <= index < len(batches)
            and record.get("item_digest") == item_digest(batches[index])
        }

    async def record(self, index: int, batch: Any, entry: dict) -> None:
        if not self.run_id:
            return
        record = {"item_digest": item_digest(batch), "entry": entry}
        async with self._lock:
            try:
                await self.storage.save_map_progress(
                    self.run_id, self.node_id, index, record
                )
            except Exception as error:
                logger.warning(
                    "[MAP] run_id=%s node_id=%s index=%s — progress not saved, a re-entry"
                    " will run this item again: %s",
                    self.run_id,
                    self.node_id,
                    index,
                    error,
                )

    async def clear(self) -> None:
        if not self.run_id:
            return
        async with self._lock:
            try:
                await self.storage.clear_map_progress(self.run_id, self.node_id)
            except Exception as error:
                logger.warning(
                    "[MAP] run_id=%s node_id=%s — progress not cleared, a re-entry"
                    " may replay saved items: %s",
                    self.run_id,
                    self.node_id,
                    error,
                )
                return
        logger.info(
            "[MAP] run_id=%s node_id=%s — progress cleared", self.run_id, self.node_id
        )
