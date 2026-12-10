from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from orchestration.file_records_move import SAVED, ProjectMove
from sandbox.opensandbox.populate import saved_files

MOVES_COLLECTION = "file_records_moves"
REPORTS_COLLECTION = "file_records_move_reports"


@dataclass
class QueueScan:
    projects: List[Tuple[str, int]] = field(default_factory=list)
    without_project: Dict[str, int] = field(default_factory=lambda: {"projects": 0, "records": 0})

    def counts(self) -> Dict[str, int]:
        return {"projects": len(self.projects), "files": sum(files for _, files in self.projects)}


@dataclass
class _Records:
    count: int = 0
    paths: set = field(default_factory=set)
    newest: Optional[datetime] = None


class FileRecordsQueue:
    def __init__(self, db, artifact_store, scope: str):
        self._db = db
        self._artifact_store = artifact_store
        self._moves = db[MOVES_COLLECTION]
        self._reports = db[REPORTS_COLLECTION]
        self.scope = scope

    async def record(self, move: ProjectMove, at: datetime) -> None:
        await self._moves.update_one(
            {"_id": f"{self.scope}:{move.project_id}"},
            {
                "$set": {
                    "scope": self.scope,
                    "project_id": move.project_id,
                    "state": move.state,
                    "moved": move.moved,
                    "present": move.present,
                    "deleted_in_sandbox": move.deleted_in_sandbox,
                    "unmovable": move.unmovable,
                    "error": move.error,
                    "commit_error": move.commit_error,
                    "updated_at": at,
                }
            },
            upsert=True,
        )

    async def totals(self) -> Dict[str, int]:
        saved = await self._moves.find({"scope": self.scope, "state": SAVED}).to_list(None)
        return {
            "projects": len(saved),
            "files_moved": sum(doc.get("moved") or 0 for doc in saved),
            "files_present": sum(doc.get("present") or 0 for doc in saved),
            "files_deleted_in_sandbox": sum(doc.get("deleted_in_sandbox") or 0 for doc in saved),
            "files_unmovable": sum(len(doc.get("unmovable") or []) for doc in saved),
        }

    async def add_report(self, report: Dict[str, Any]) -> None:
        await self._reports.insert_one({"scope": self.scope, **report})

    async def reports(self, limit: int) -> List[Dict[str, Any]]:
        cursor = self._reports.find({"scope": self.scope}).sort("_id", -1).limit(limit)
        return [
            {key: value for key, value in doc.items() if key != "_id"}
            for doc in await cursor.to_list(limit)
        ]

    async def scan(self) -> QueueScan:
        saved = set(await self._moves.distinct("project_id", {"scope": self.scope, "state": SAVED}))
        by_project = await self._live_records()
        ids = [project_id for project_id in by_project if project_id]
        existing = set(await self._db.projects.distinct("project_id", {"project_id": {"$in": ids}}))
        scan = QueueScan()
        for project_id, records in by_project.items():
            if project_id not in existing:
                scan.without_project["projects"] += 1
                scan.without_project["records"] += records.count
        ordered = sorted(
            (
                (project_id, records)
                for project_id, records in by_project.items()
                if project_id in existing and project_id not in saved
            ),
            key=lambda item: (item[1].newest or datetime.min, item[0]),
            reverse=True,
        )
        scan.projects = [(project_id, len(records.paths)) for project_id, records in ordered]
        scan.projects += await self._context_only(saved)
        return scan

    async def _context_only(self, saved: set) -> List[Tuple[str, int]]:
        """Projects from before file records, whose sandbox gets the old context's artifacts.
        They have no record to date them, so they go last."""
        # Deleted records count too: once all of a project's records are deleted, so are its
        # files, yet its old context still holds copies of them.
        with_records = await self._db.file_artifacts.distinct("project_id")
        cursor = self._db.projects.find(
            {
                "project_id": {"$nin": [*with_records, None, ""]},
                "context.artifacts": {"$exists": True, "$ne": []},
            },
            {"project_id": 1},
        )
        queued = []
        async for doc in cursor:
            if doc["project_id"] in saved:
                continue
            files = await saved_files(self._artifact_store, doc["project_id"])
            if files:
                queued.append((doc["project_id"], len(files)))
        return sorted(queued)

    async def _live_records(self) -> Dict[str, _Records]:
        by_project: Dict[str, _Records] = {}
        cursor = self._db.file_artifacts.find(
            {"deleted_at": None}, {"project_id": 1, "path": 1, "updated_at": 1}
        )
        async for doc in cursor:
            records = by_project.setdefault(doc.get("project_id") or "", _Records())
            records.count += 1
            records.paths.add(doc.get("path"))
            moment = doc.get("updated_at")
            if isinstance(moment, datetime) and (records.newest is None or moment > records.newest):
                records.newest = moment
        return by_project
