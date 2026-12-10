"""
Project Loader - Lazy Loading & Recovery

Projects are NOT loaded at startup. They are loaded on-demand when user accesses them.

Section 2.4 of TASKS.MD
"""

from typing import Dict, Any, Optional, Set, List
from dataclasses import dataclass, field
import asyncio
import logging

from storage.message_store import TOOL_LEDGER_TYPES

logger = logging.getLogger(__name__)


@dataclass
class ProjectState:
    """Represents the loaded state of a project."""
    project: Dict[str, Any]
    context: Dict[str, Any] = field(default_factory=dict)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    approvals: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    deployment: Optional[Dict[str, Any]] = None
    container_ready: bool = False
    deployment_ready: Optional[bool] = None
    needs_container_recovery: bool = False
    needs_deployment_recovery: bool = False
    recovery_in_progress: bool = False


class ProjectLoader:
    """
    Lazy project loader. Nothing loaded until accessed.
    """
    
    def __init__(
        self,
        storage_backend,
        container_manager,
        artifact_store,
        message_store=None,
        event_emitter=None,
    ):
        self.storage = storage_backend
        self.container_manager = container_manager
        self.artifact_store = artifact_store
        self.message_store = message_store
        self.event_emitter = event_emitter
        
        # Track which projects are loaded (in-memory cache)
        self.loaded_projects: Set[str] = set()
        self._project_cache: Dict[str, ProjectState] = {}
        self._loading_locks: Dict[str, asyncio.Lock] = {}
    
    async def startup_init(self):
        """
        Minimal startup - NO full project loading.
        
        This is intentionally empty. Projects are loaded on-demand.
        """
        logger.info("ProjectLoader initialized (lazy mode - no projects loaded)")
    
    def _get_lock(self, project_id: str) -> asyncio.Lock:
        """Get or create a lock for a project to prevent concurrent loading."""
        if project_id not in self._loading_locks:
            self._loading_locks[project_id] = asyncio.Lock()
        return self._loading_locks[project_id]
    
    async def load_project(self, project_id: str, force_reload: bool = False) -> ProjectState:
        """
        Load project on-demand when user accesses it.
        
        This is the main entry point for lazy loading.
        
        Args:
            project_id: Project identifier
            force_reload: Force reload even if cached
            
        Returns:
            ProjectState with all project data and health status
        """
        async with self._get_lock(project_id):
            # Check cache first
            if not force_reload and project_id in self._project_cache:
                return self._project_cache[project_id]
            
            logger.info(f"Loading project on-demand: {project_id}")
            
            # 1. Load basic project info from DB
            project = await self.storage.load_project(project_id)
            if not project:
                raise ProjectNotFoundError(project_id)
            
            # 2. Load context (for requirements/plan data)
            context = await self.storage.load_context(project_id) or {}
            
            # 3. Load messages (conversation shape only — without the
            # exclusion every cold load hauls tool_result bodies up to 512KB
            # each into a field nothing currently reads)
            messages = []
            if self.message_store:
                try:
                    messages = await self.message_store.get_messages(
                        project_id, exclude_types=list(TOOL_LEDGER_TYPES)
                    )
                except Exception as e:
                    logger.warning(f"Failed to load messages: {e}")
            
            # 4. Load pending approvals from messages (SINGLE SOURCE OF TRUTH)
            approvals = []
            try:
                if self.message_store:
                    approvals = await self.message_store.get_pending_approvals_for_project(project_id)
            except Exception as e:
                logger.warning(f"Failed to load approvals: {e}")
            
            # 5. Load file artifacts
            artifacts = []
            if self.artifact_store:
                try:
                    artifacts = await self.artifact_store.get_all_files(project_id)
                except Exception as e:
                    logger.warning(f"Failed to load artifacts: {e}")
            
            container_ready = False
            needs_container_recovery = False
            if self.container_manager:
                container_ready = await self._check_container_health(project_id)
                needs_container_recovery = self.container_manager.recovery_needed(project_id)
            
            # Build state object
            state = ProjectState(
                project=project,
                context=context,
                messages=messages,
                approvals=approvals,
                artifacts=artifacts,
                container_ready=container_ready,
                needs_container_recovery=needs_container_recovery,
            )
            
            # Cache the state
            self._project_cache[project_id] = state
            self.loaded_projects.add(project_id)
            
            logger.info(
                f"Project loaded: {project_id} "
                f"(container_ready={container_ready}, "
                f"artifacts={len(artifacts)}, "
                f"needs_recovery={needs_container_recovery})"
            )
            
            return state
    
    async def _check_container_health(self, project_id: str) -> bool:
        """Check if container exists and is healthy."""
        if not self.container_manager:
            return False
        
        try:
            status = await self.container_manager.get_container_status(project_id)
            return status.get("active", False) and status.get("environment_id") is not None
        except Exception as e:
            logger.debug(f"Container health check failed: {e}")
            return False
    
    async def recover_container(self, project_id: str) -> Dict[str, Any]:
        if not self.container_manager or not self.artifact_store:
            return {"status": "failed", "reason": "missing_dependencies"}
        
        logger.info(f"Starting container recovery for project: {project_id}")
        
        # Mark recovery in progress
        if project_id in self._project_cache:
            self._project_cache[project_id].recovery_in_progress = True
        
        try:
            # Emit recovery started event
            if self.event_emitter:
                # Container is one-per-project — recovery events are project-scoped,
                # not run-scoped. run_id=None so they show across all runs.
                await self.event_emitter.emit("container_recovery_started", None, {
                    "project_id": project_id,
                })

            return await self._reopen_for_recovery(project_id)

        except Exception as e:
            logger.error(f"Container recovery failed: {e}")
            
            if project_id in self._project_cache:
                self._project_cache[project_id].recovery_in_progress = False
            
            if self.event_emitter:
                await self.event_emitter.emit("container_recovery_failed", None, {
                    "project_id": project_id,
                    "error": str(e),
                })
            
            return {"status": "failed", "reason": str(e)}
    
    async def _reopen_for_recovery(self, project_id: str) -> Dict[str, Any]:
        manager = self.container_manager
        if not manager.enabled:
            self._finish_recovery(project_id, recovered=False)
            return {"status": "simulated", "reason": "sandbox_disabled", "container_id": None}
        manager.clear_session_unavailable(project_id)
        previous = manager.containers.get(project_id)
        container = await manager.get_or_create_container(project_id)
        if container.get("client") is None:
            reason = container.get("error") or "the sandbox could not be opened"
            manager.mark_session_unavailable(project_id, reason=reason)
            self._finish_recovery(project_id, recovered=False)
            logger.warning("[RECOVERY] reopen failed project=%s reason=%s", project_id, reason)
            return {"status": "failed", "reason": reason, "container_id": None}
        opened_from = container.get("opened_from")
        skipped: List[Dict[str, str]] = []
        if container is previous:
            mode, restored = "reattach", 0
        elif container.get("populated") or opened_from == "image":
            mode, restored = "database", int(container.get("files_restored") or 0)
            skipped = list(container.get("restore_skipped") or [])
        elif opened_from == "snapshot":
            mode, restored = "snapshot", 0
        else:
            mode, restored = "reattach", 0
        self._finish_recovery(project_id, recovered=True)
        if self.event_emitter:
            await self.event_emitter.emit("container_recovery_completed", None, {
                "project_id": project_id,
                "files_restored": restored,
                "errors": len(skipped),
                "recovery_mode": mode,
            })
        logger.info(
            "[RECOVERY] reopened project=%s sandbox=%s mode=%s files_restored=%d skipped=%d",
            project_id,
            container.get("environment_id"),
            mode,
            restored,
            len(skipped),
        )
        result = {
            "status": "ready",
            "recovery_mode": mode,
            "container_id": container.get("environment_id"),
            "files_restored": restored,
        }
        if skipped:
            result["errors"] = skipped
        return result

    def _finish_recovery(self, project_id: str, *, recovered: bool) -> None:
        state = self._project_cache.get(project_id)
        if state is None:
            return
        state.recovery_in_progress = False
        if recovered:
            state.container_ready = True
            state.needs_container_recovery = False

    def build_recovery_prompt(self, state: ProjectState) -> Optional[Dict[str, Any]]:
        """Build a user-friendly recovery prompt based on project state."""
        prompts = []
        
        if state.needs_container_recovery:
            prompts.append({
                "type": "container_recovery",
                "message": "Your project environment needs to be restored. "
                          f"We have {len(state.artifacts)} files saved that can be recovered.",
                "action": "recover_container",
                "auto_recover": True,  # Can auto-recover containers
            })
        
        if state.needs_deployment_recovery:
            deployment = state.deployment or {}
            prompts.append({
                "type": "deployment_recovery",
                "message": "Your deployment is down. Would you like to redeploy?",
                "action": "redeploy",
                "deployment_id": deployment.get("deployment_id"),
                "slug": deployment.get("slug"),
                "auto_recover": False,  # Requires user confirmation
            })
        
        if not prompts:
            return None
        
        return {
            "needs_recovery": True,
            "prompts": prompts,
        }
    
    def get_project_status(self, project_id: str) -> Dict[str, Any]:
        """Get current status of a loaded project."""
        if project_id not in self._project_cache:
            return {"status": "not_loaded", "project_id": project_id}
        
        state = self._project_cache[project_id]
        if self.container_manager:
            # Whether the last open failed changes after the load; the cached flag would not.
            state.needs_container_recovery = self.container_manager.recovery_needed(project_id)

        # Determine overall status
        if state.recovery_in_progress:
            status = "recovering"
        elif state.needs_container_recovery or state.needs_deployment_recovery:
            status = "needs_recovery"
        elif state.container_ready:
            status = "ready"
        else:
            status = "loaded"
        
        return {
            "status": status,
            "project_id": project_id,
            "container_ready": state.container_ready,
            "deployment_ready": state.deployment_ready,
            "needs_container_recovery": state.needs_container_recovery,
            "needs_deployment_recovery": state.needs_deployment_recovery,
            "recovery_in_progress": state.recovery_in_progress,
            "artifact_count": len(state.artifacts),
            "recovery_prompt": self.build_recovery_prompt(state),
        }
    
    def unload_project(self, project_id: str) -> None:
        """Remove project from cache (e.g., after long inactivity)."""
        self._project_cache.pop(project_id, None)
        self.loaded_projects.discard(project_id)
    
    def is_loaded(self, project_id: str) -> bool:
        """Check if a project is currently loaded."""
        return project_id in self.loaded_projects


class ProjectNotFoundError(Exception):
    """Raised when a project is not found in the database."""
    
    def __init__(self, project_id: str):
        self.project_id = project_id
        super().__init__(f"Project not found: {project_id}")
