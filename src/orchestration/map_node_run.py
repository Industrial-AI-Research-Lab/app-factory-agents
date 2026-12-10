import asyncio
import logging
from types import SimpleNamespace
from typing import List

from orchestration.map_node_contract import map_setting
from orchestration.map_node_item import (
    bound_item_outcome,
    build_item_task,
    item_agent,
    item_failure,
    item_key_value,
    judge_item_result,
)
from orchestration.map_node_progress import MapProgress
from orchestration.node_bindings import node_bindings
from schemas import EventSchema
from tools.value_references import ValueReferenceError

logger = logging.getLogger(__name__)


class _TokenCancelled(Exception):
    pass


class MapRun:
    def __init__(self, runner, node, project_id, project, agent, batches, metadata):
        self.runner = runner
        self.node = node
        self.project_id = project_id
        self.project = project
        self.agent = agent
        self.batches = batches
        self.metadata = metadata
        self.run_id = project.get("run_id")
        self.progress = MapProgress(runner.orch.storage, self.run_id, node["id"])
        self.semaphore = asyncio.Semaphore(map_setting(node, "concurrency"))
        self.succeeded = 0
        self.failed = 0

    async def execute(self, entry_feedback):
        node, total = self.node, len(self.batches)
        done = await self.progress.completed(self.batches)
        pending = [index for index in range(total) if index not in done]
        self.succeeded = len(done)
        logger.info(
            "[MAP] project_id=%s node_id=%s total=%s reused=%s — started",
            self.project_id,
            node["id"],
            total,
            len(done),
        )
        await self._emit(
            EventSchema.MAP_STARTED,
            total=total,
            reused=len(done),
            label=node.get("label"),
            agent_type=node.get("agent_type"),
            batch_size=map_setting(node, "batch_size"),
            concurrency=map_setting(node, "concurrency"),
        )
        status = "failed"
        try:
            results = await self._run_items(pending, entry_feedback)
            if results is None or self._cancelled():
                status = "cancelled"
                logger.info(
                    "[MAP] project_id=%s node_id=%s — cancelled",
                    self.project_id,
                    node["id"],
                )
                return {"status": "cancelled", "node_id": node["id"]}
            entries = {**done, **dict(zip(pending, results))}
            result = await self._finish([entries[index] for index in range(total)])
            status = result["status"]
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            # In `finally` so a cancel, a timeout or a crash still closes the
            # pass the UI shows as running.
            await self._emit(
                EventSchema.MAP_COMPLETED,
                status=status,
                succeeded=self.succeeded,
                failed=self.failed,
            )

    async def _finish(self, ordered):
        node, key = self.node, self.node["writes"][0].strip()
        failed = [entry for entry in ordered if entry["status"] != "completed"]
        logger.info(
            "[MAP] project_id=%s node_id=%s key=%s succeeded=%s failed=%s — finished",
            self.project_id,
            node["id"],
            key,
            len(ordered) - len(failed),
            len(failed),
        )
        result = {
            "status": "completed",
            "node_id": node["id"],
            "node_type": "map",
            "items": ordered,
        }
        if not failed:
            outputs = [entry["output"] for entry in ordered]
            try:
                value = await self._bound(outputs)
            except ValueReferenceError as error:
                logger.warning(
                    "[MAP] project_id=%s node_id=%s binding=%s code=%s path=%s"
                    " — merged output refused; nothing written, progress cleared",
                    self.project_id,
                    node["id"],
                    node.get("binding"),
                    error.code,
                    error.path,
                )
                # Replaying the saved answers on re-entry would be refused again.
                await self.progress.clear()
                return {
                    **result,
                    "status": "failed",
                    "reason": error.code,
                    "error": str(error),
                }
            await self.project["shared_context"].write_context_key(key, value)
            return {**result, "output": {key: value}}
        # The key is written only whole; completed items wait in progress for
        # the re-entry that runs the failed ones.
        return {
            **result,
            "status": "failed",
            "reason": "map_items_failed",
            "error": f"{len(failed)} of {len(ordered)} items failed in map node"
            f" '{node['id']}'",
            "failed": [
                {
                    "index": entry["index"],
                    "key": entry["key"],
                    "errors": entry["errors"],
                }
                for entry in failed
            ],
        }

    async def _bound(self, outputs):
        binding = self.node.get("binding")
        if not binding:
            return outputs
        holder = SimpleNamespace(shared_context=self.project["shared_context"])
        bindings = node_bindings(self.node["id"])
        return await bindings.bind_map_output(
            holder, binding, outputs, self.node, self.batches
        )

    async def _run_items(self, pending, feedback):
        """None when the project token fired. A TaskGroup cancels and awaits
        every item when one raises or the node itself is cancelled, so no
        item outlives the node."""
        results = {}
        token = self.project.get("token")

        async def run_one(index):
            results[index] = await self._run_item(index, feedback)

        async def watch():
            await token.wait()
            raise _TokenCancelled

        try:
            async with asyncio.TaskGroup() as group:
                items = [group.create_task(run_one(index)) for index in pending]
                watcher = group.create_task(watch()) if token is not None else None
                if items:
                    await asyncio.wait(items)
                if watcher is not None:
                    watcher.cancel()
        except BaseExceptionGroup as error:
            _, rest = error.split(_TokenCancelled)
            if rest is not None:
                raise rest.exceptions[0]
            return None
        return [results[index] for index in pending]

    def _cancelled(self):
        token = self.project.get("token")
        if token is not None and token.is_cancelled():
            return True
        return self.runner.orch._is_cancelled(self.project_id)

    async def _run_item(self, index, entry_feedback):
        batch = self.batches[index]
        errors: List[str] = []
        feedback = entry_feedback
        async with self.semaphore:
            for attempt in range(1, map_setting(self.node, "max_item_attempts") + 1):
                if self._cancelled():
                    return self._entry(index, "failed", None, errors or ["cancelled"])
                task = build_item_task(
                    self.node,
                    self.project_id,
                    self.run_id,
                    self.metadata,
                    self.batches,
                    index,
                    feedback,
                )
                fields = {
                    "index": index,
                    "key": item_key_value(self.node, batch, index),
                    "task_id": task["task_id"],
                }
                await self._emit(
                    EventSchema.MAP_ITEM_STARTED, attempt=attempt, **fields
                )
                outcome = await self._attempt(task, batch)
                await self._emit(
                    EventSchema.MAP_ITEM_FINISHED,
                    attempt=attempt,
                    status="failed" if outcome.errors else "completed",
                    errors=outcome.codes,
                    **fields,
                )
                if not outcome.errors:
                    entry = self._entry(index, "completed", outcome.output, [])
                    await self.progress.record(index, batch, entry)
                    self.succeeded += 1
                    return entry
                errors = outcome.errors
                feedback = "\n\n".join(
                    part for part in (entry_feedback, outcome.feedback) if part
                )
                logger.warning(
                    "[MAP] project_id=%s node_id=%s index=%s attempt=%s codes=%s"
                    " — item failed",
                    self.project_id,
                    self.node["id"],
                    index,
                    attempt,
                    outcome.codes,
                )
                if not outcome.retry:
                    break
        self.failed += 1
        return self._entry(index, "failed", None, errors)

    async def _attempt(self, task, batch):
        try:
            result = await self.runner.phase_runner.run_task_with_agent(
                self.project_id,
                task,
                item_agent(self.agent),
                phase=self.node.get("phase_label"),
            )
        except Exception as error:
            logger.exception(
                "[MAP] project_id=%s node_id=%s task_id=%s — item task raised",
                self.project_id,
                self.node["id"],
                task["task_id"],
            )
            return item_failure(f"agent error: {error}", "agent_error")
        outcome = await judge_item_result(
            result, self.node.get("item_checks") or [], batch
        )
        return bound_item_outcome(self.node, outcome, batch)

    def _entry(self, index, status, output, errors):
        return {
            "key": item_key_value(self.node, self.batches[index], index),
            "index": index,
            "status": status,
            "output": output,
            "errors": errors,
        }

    async def _emit(self, event_type, **fields):
        payload = {"project_id": self.project_id, "node_id": self.node["id"], **fields}
        try:
            await self.runner.orch.event_emitter.emit(event_type, self.run_id, payload)
        except Exception as error:
            logger.warning(
                "[MAP] event=%s node_id=%s — emit failed: %s",
                event_type,
                self.node["id"],
                error,
            )
