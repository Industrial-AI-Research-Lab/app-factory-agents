"""
Project Manager

Handles project lifecycle:
- Start new projects
- Cancel projects
- Generate project titles
- State recovery from database
- Agent cloning per project
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
import asyncio
import uuid
import logging
import inspect
import copy

from context.shared_context import SharedContext
from agents.agent_clone import clone_agent_for_task
from orchestration.cancellation import CancellationToken
from orchestration.terminal_attempt import task_attempt
from orchestration.backend_boot import get_backend_boot_id
from orchestration.workflow_task_lifecycle import (
    ABNORMAL_TERMINAL_RESUME_BLOCKED,
    UNEXPECTED_CANCEL_REASON,
    WorkflowTaskOutcome,
    classify_workflow_task_outcome,
    is_workflow_task_explicit_cancel,
    mark_workflow_task_explicit_cancel,
)
from schemas import EventSchema
from storage.mongo_backend import MongoStorageBackend
from storage.project_slots import ProjectSlots
from storage.terminal_transition import TerminalTransitionConflict
from storage.project_finish import TERMINAL_PROJECT_STATUSES
from tools.agent_allowed_tools import (
    apply_agent_tool_allowlist_normalization,
    apply_legacy_builtin_allow_remap,
    effective_allowed_tool_ids,
)
from config.agent_loader import load_tenant_agent_prototypes
from orchestration.project_configuration import (
    ProjectConfigurationMissingError,
    build_agents_from_project_configuration,
    log_configuration_source,
    referenced_configuration_id,
    require_project_configuration,
)
from llm.agent_model_params import (
    EffectiveAgentModelParams,
)
from llm.connection_profile import route_project_workflow
from llm.effective_agent_model_validation import (
    AgentModelParamsTarget,
    validate_effective_agent_model_params,
)
from utils.run_config import normalize_run_config

logger = logging.getLogger(__name__)

_SPEND_STOP_RETRY_DELAYS = (1.0, 2.0)


class ProjectManager:
    """
    Manages project lifecycle and state.
    
    Handles project creation, cancellation, and recovery.
    """
    
    def __init__(
            self,
            storage_backend,
            llm_client,
            event_emitter,
            container_manager=None,
            message_store=None,
            run_config_store=None,
    ):
        self.storage = storage_backend
        self.llm_client = llm_client
        self.event_emitter = event_emitter
        self.container_manager = container_manager
        self.message_store = message_store
        self.run_config_store = run_config_store or getattr(storage_backend, "run_config_store", None)

        # Active projects (in-memory state)
        self.active_projects: Dict[str, Dict] = {}
        
        # Track running workflow tasks and per-project locks
        self.project_tasks: Dict[str, asyncio.Task] = {}
        self.project_locks: Dict[str, asyncio.Lock] = {}
        # Set synchronously in done-callback before async finalize; blocks rehydrate
        # spawn while terminal state is still being persisted (AppFactory-274).
        self._pending_workflow_finalizes: set[str] = set()

    def _get_run_config_store(self):
        """Return injected run config store or storage-backed fallback."""
        return self.run_config_store or getattr(self.storage, "run_config_store", None)

    @staticmethod
    def _get_project_model_id(project_data: Dict[str, Any]) -> Optional[str]:
        """Return canonical model_id, falling back to legacy model_override only if absent."""
        if "model_id" in project_data:
            return project_data.get("model_id")
        return project_data.get("model_override")

    async def _require_pinned_run_config(self, run_config_id: Optional[str]) -> None:
        """Raise LookupError when a create pin no longer resolves to a document.

        DELETE reassign only sees projects already in memory/Mongo. Create holds
        the pin through title LLM before registration; re-check closes that
        window so we 422 instead of persisting a dead UUID.
        """
        pin = str(run_config_id or "").strip()
        if not pin:
            return
        store = self._get_run_config_store()
        if store is None:
            logger.warning(
                "[RUN_CONFIG] run_config_id=%s — store unavailable, skipping pin alive check",
                pin,
            )
            return
        if hasattr(store, "canonical_project_run_config_id"):
            await store.canonical_project_run_config_id(pin)
            return
        doc = await store.get_config(pin) if hasattr(store, "get_config") else None
        if doc is None:
            raise LookupError(f"Run configuration '{pin}' not found")

    async def _abandon_unregistered_start(
        self, *, project_id: str, run_id: str
    ) -> None:
        """Remove run/project/messages created before pin check failed (never registered)."""
        try:
            if hasattr(self.storage, "update_run_status"):
                await self.storage.update_run_status(run_id, "cancelled")
        except Exception as exc:
            logger.warning(
                "[RUN_CONFIG] project_id=%s run_id=%s — abandon status update failed: %s",
                project_id,
                run_id,
                exc,
            )
        try:
            if hasattr(self.storage, "delete_run"):
                await self.storage.delete_run(run_id)
        except Exception as exc:
            logger.warning(
                "[RUN_CONFIG] project_id=%s run_id=%s — abandon delete_run failed: %s",
                project_id,
                run_id,
                exc,
            )
        if self.message_store is not None and hasattr(
            self.message_store, "delete_messages_after_sequence"
        ):
            try:
                await self.message_store.delete_messages_after_sequence(
                    project_id, 0, include_target=True
                )
            except Exception as exc:
                logger.warning(
                    "[RUN_CONFIG] project_id=%s — abandon message cleanup failed: %s",
                    project_id,
                    exc,
                )
        projects = getattr(self.storage, "projects", None)
        if projects is not None and hasattr(projects, "delete_one"):
            try:
                await projects.delete_one({"project_id": project_id})
            except Exception as exc:
                logger.warning(
                    "[RUN_CONFIG] project_id=%s — abandon project delete failed: %s",
                    project_id,
                    exc,
                )

    async def _delete_project_configuration_after_failed_start(self, project_id: str) -> None:
        delete = getattr(self.storage, "delete_project_configuration_by_project_id", None)
        if delete is None:
            logger.warning(
                "[EXECUTE] project_id=%s source=project — configuration cleanup unavailable",
                project_id,
            )
            return
        try:
            await delete(project_id)
        except Exception as exc:
            logger.warning(
                "[EXECUTE] project_id=%s source=project — configuration cleanup failed: %s",
                project_id,
                exc,
            )

    async def _load_run_config(
        self,
        project_id: str,
        run_config_id: Optional[str],
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load and normalize run configuration for a project."""
        if not run_config_id:
            return {}

        run_config_store = self._get_run_config_store()
        if not run_config_store:
            logger.warning(
                "[RUN_CONFIG] project_id=%s run_config_id=%s - run_config_store unavailable, skipping config load",
                project_id,
                run_config_id,
            )
            return {}

        if hasattr(run_config_store, "get_effective_config_dict"):
            run_config = await run_config_store.get_effective_config_dict(
                run_config_id,
                tenant_id=tenant_id,
            )
        else:
            run_config = await run_config_store.get_config(run_config_id)
        if run_config is None:
            logger.warning(
                "[RUN_CONFIG] project_id=%s run_config_id=%s - config not found during load",
                project_id,
                run_config_id,
            )
            raise LookupError(f"Run configuration '{run_config_id}' not found")

        return normalize_run_config(run_config)

    @staticmethod
    def _resolve_approval_mode(
        requested: Optional[str],
        run_config: Optional[Dict[str, Any]],
    ) -> str:
        """Effective approval mode: explicit request > run config > "human".

        Only "human"/"auto" count at each tier; anything else (including None,
        meaning "the caller didn't choose") falls through to the next tier, so a
        stray or unknown value can never silently disable the human gates.
        """
        valid = {"human", "auto"}
        if requested in valid:
            return requested  # type: ignore[return-value]
        rc_mode = (run_config or {}).get("approval_mode")
        if rc_mode in valid:
            return rc_mode
        return "human"

    def is_cancelled(self, project_id: str) -> bool:
        """Check if a project has been cancelled."""
        proj = self.active_projects.get(project_id)
        return bool(proj and proj.get("cancelled"))

    @staticmethod
    def _runtime_deps_from_agent_pool(agent_pool: List[Any]) -> Dict[str, Any]:
        """Copy injected runtime deps from the orchestrator's registered agent pool."""
        for agent in agent_pool or []:
            if getattr(agent, "llm_client", None) is not None:
                return {
                    "llm_client": agent.llm_client,
                    "tool_registry": getattr(agent, "tool_registry", None),
                    "event_emitter": getattr(agent, "event_emitter", None),
                    "mcp_executor": getattr(agent, "mcp_executor", None),
                }
        return {}

    async def _resolve_agent_pool_for_project(
        self,
        agent_pool: List[Any],
        tenant_id: Optional[str],
        project: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """The project's own agents when it references a configuration (raises
        ProjectConfigurationMissingError if it is missing or not this project's);
        else the tenant's prototypes if ``tenant_id`` is set, else ``agent_pool``."""
        project = project or {}
        project_id = str(project.get("project_id") or "")
        if referenced_configuration_id(project):
            log_configuration_source(project_id, "project")
            document = await require_project_configuration(self.storage, project)
            deps = self._runtime_deps_from_agent_pool(agent_pool)
            if deps.get("llm_client") is None and self.llm_client is not None:
                deps = {**deps, "llm_client": self.llm_client}
            if deps.get("event_emitter") is None and self.event_emitter is not None:
                deps = {**deps, "event_emitter": self.event_emitter}
            return build_agents_from_project_configuration(document, deps)
        tid = str(tenant_id or "").strip()
        if not tid or not self.storage:
            log_configuration_source(project_id, "library")
            return agent_pool
        log_configuration_source(project_id, "library")
        prototypes = await load_tenant_agent_prototypes(self.storage, tid)
        deps = self._runtime_deps_from_agent_pool(agent_pool)
        llm_client = deps.get("llm_client") or self.llm_client
        event_emitter = deps.get("event_emitter") or self.event_emitter
        tool_registry = deps.get("tool_registry")
        mcp_executor = deps.get("mcp_executor")
        for agent in prototypes:
            agent.inject_dependencies(
                shared_context=None,
                tool_registry=tool_registry,
                llm_client=llm_client,
                event_emitter=event_emitter,
                mcp_executor=mcp_executor,
            )
        logger.info(
            "[PROJECT] tenant_id=%s resolved_prototypes=%d runtime_deps_injected=%s",
            tid,
            len(prototypes),
            llm_client is not None,
        )
        return prototypes

    async def validate_effective_agent_model_params(
        self,
        agent_pool: List[Any],
        *,
        run_config: Optional[Dict[str, Any]],
        project_model: Optional[str],
        force_project_model: bool,
        project_reasoning_effort: Optional[str],
        project_temperature: Optional[float] = None,
    ) -> Dict[str, EffectiveAgentModelParams]:
        """Validate the fully resolved model triple for every project agent."""
        targets: list[AgentModelParamsTarget] = []
        for agent in agent_pool:
            runtime_id = str(getattr(agent, "agent_id", "") or "")
            agent_id = runtime_id.split("@", 1)[0]
            config = getattr(agent, "config", {}) or {}
            targets.append(
                AgentModelParamsTarget(
                    agent_id=agent_id,
                    model=getattr(agent, "model", None) or config.get("model"),
                    temperature=getattr(
                        agent,
                        "temperature",
                        config.get("temperature"),
                    ),
                    reasoning_effort=getattr(
                        agent,
                        "reasoning_effort",
                        config.get("reasoning_effort"),
                    ),
                )
            )

        return await validate_effective_agent_model_params(
            targets,
            run_config=run_config,
            storage=self.storage,
            project_model=project_model,
            force_project_model=force_project_model,
            project_reasoning_effort=project_reasoning_effort,
            project_temperature=project_temperature,
            allow_legacy_reasoning_fallback=True,
        )
    
    @route_project_workflow
    async def _restore_effective_agent_model_params(self, project_id: str) -> None:
        project = self.active_projects[project_id]
        shared_context = project["shared_context"]
        try:
            effective = await self.validate_effective_agent_model_params(
                project["resolved_agent_pool"],
                run_config=shared_context.cache.get("run_config"),
                project_model=project.get("model_id"),
                force_project_model=bool(project.get("force_model")),
                project_reasoning_effort=project.get("reasoning_effort"),
                project_temperature=project.get("temperature"),
            )
        except Exception as exc:
            # Unlike a new run, a stored project must still load to be resumed,
            # approved or reverted, so a failed check leaves its stored values.
            logger.warning(
                "[MODEL_PARAMS] project_id=%s — could not recompute agent model "
                "parameters on restore; agents use their stored values: %r",
                project_id,
                exc,
            )
            return
        setattr(shared_context, "_effective_agent_model_params", effective)

    def create_project_agents(
            self,
            project_id: str,
            shared_context: SharedContext,
            token: CancellationToken,
            agent_pool: List[Any],
    ) -> List[Any]:
        """Create per-project agent clones with injected context and token."""
        clones: List[Any] = []
        for proto in agent_pool:
            a = clone_agent_for_task(proto)
            a.allowed_tools = list(getattr(proto, "allowed_tools", []) or [])
            a.allowed_mcp_tools = list(getattr(proto, "allowed_mcp_tools", []) or [])
            targets = getattr(proto, "allowed_delegation_targets", None)
            a.allowed_delegation_targets = list(targets) if isinstance(targets, list) else targets
            a.config = apply_agent_tool_allowlist_normalization(
                copy.deepcopy(getattr(proto, "config", {}) or {})
            )
            a.allowed_tools = list(a.config.get("allowed_tools") or [])
            a.allowed_mcp_tools = list(a.config.get("allowed_mcp_tools") or [])
            a._effective_allowed_tools = effective_allowed_tool_ids(a.config)
            a.shared_context = shared_context
            try:
                setattr(a, "cancellation_token", token)
            except Exception:
                pass
            try:
                a.agent_id = f"{getattr(a, 'agent_id', 'agent')}@{project_id}"
            except Exception:
                pass
            # Preserve orchestrator-injected runtime deps from prototype
            if getattr(proto, "llm_client", None):
                a.llm_client = proto.llm_client
            if getattr(proto, "tool_registry", None):
                a.tool_registry = proto.tool_registry
            if getattr(proto, "event_emitter", None):
                a.event_emitter = proto.event_emitter
            if hasattr(proto, "mcp_executor") and proto.mcp_executor:
                a.mcp_executor = proto.mcp_executor
            if hasattr(proto, "deploy_service") and proto.deploy_service:
                a.deploy_service = proto.deploy_service
            # Leftover builtin UUID / {tenant}__wire → wire while registry still
            # holds the mapping; migration delete would otherwise strand clones.
            apply_legacy_builtin_allow_remap(a)
            clones.append(a)
        for clone in clones:
            try:
                clone.agent_pool = clones
            except Exception:
                pass
        return clones
    
    def reinstate_runtime(self, project_id: str, sc: SharedContext, agent_pool: List[Any]) -> None:
        """Reinstate runtime state after revert (clear cancel flags, fresh token and clones)."""
        proj = self.active_projects.get(project_id)
        if not proj:
            return
        proj["cancelled"] = False
        proj.pop("_spend_stop_requested", None)
        proj.pop("_spend_stop_owner", None)
        proj.pop("_spend_stop_decided", None)
        # Bump epoch so in-flight abnormal finalizers from the pre-revert workflow
        # cannot overwrite the restored project with failed.
        proj["workflow_epoch"] = int(proj.get("workflow_epoch") or 0) + 1
        setattr(sc, "_cancelled", False)
        # Fresh token and clones
        token = CancellationToken()
        pool = proj.get("resolved_agent_pool") or agent_pool
        clones = self.create_project_agents(project_id, sc, token, pool)
        proj["token"] = token
        proj["agents"] = clones

    async def generate_project_title(
            self,
            user_prompt: str,
            api_key_override: Optional[str] = None,
            fallback_models_override: Optional[List[str]] = None,
            run_config: Optional[Dict[str, Any]] = None,
            base_model: Optional[str] = None,
            force_model: bool = False,
    ) -> str:
        """
        Generate a concise project title from user prompt using gpt-5-nano.

        Args:
            user_prompt: User's project description
            force_model: When True, base_model wins over run_config entries.

        Returns:
            Generated project title (max 60 chars)
        """
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You generate concise, descriptive project titles. "
                               "Output ONLY the title, nothing else. "
                               "Keep it under 60 characters. "
                               "Use title case. No quotes or punctuation at the end."
                },
                {
                    "role": "user",
                    "content": f"Create a project title for this request:\n\n{user_prompt}"
                }
            ]
            if force_model and base_model:
                model = base_model
                fallback_models_override = []
            else:
                normalized_run_config = normalize_run_config(run_config)
                models = normalized_run_config.get("models", {})
                model = models.get("project_name") or models.get("default") or base_model or "gpt-5-nano"

            response = await self.llm_client.chat_completion(
                messages=messages,
                model=model,
                temperature=1.0,
                api_key_override=api_key_override,
                fallback_models_override=fallback_models_override,
            )
            
            title = response.get("content", "") if isinstance(response, dict) else response
            title = title.strip().strip('"').strip("'")
            if len(title) > 60:
                title = title[:57] + "..."
            
            return title
            
        except Exception as e:
            fallback_title = user_prompt[:50] + "..." if len(user_prompt) > 50 else user_prompt
            print(f"⚠️  Title generation failed: {e}. Using fallback: {fallback_title}")
            return fallback_title

    async def start_project(
        self,
        user_prompt: str,
        agent_pool: List[Any],
        project_name: Optional[str] = None,
        approval_mode: Optional[str] = None,
        api_key_override: Optional[str] = None,
        explicit_bifrost_key: Optional[str] = None,
        model_override: Optional[str] = None,
        fallback_models_override: Optional[List[str]] = None,
        force_model: bool = False,
        workflow_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        run_config_id: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        temperature: Optional[float] = None,
        created_by: Optional[str] = None,
        llm_connection_identity: Optional[Dict[str, Any]] = None,
        project_configuration: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Start a new project.
        
        Args:
            user_prompt: User's project description
            agent_pool: List of prototype agents to clone
            project_name: Optional project name
            approval_mode: "human" (blocks for approval), "auto" (skips approval
                gates), or None to inherit from the run config (falling back to
                "human" when neither is set)
            api_key_override: Optional API key override

        Returns:
            project_id: Unique identifier for this project
        """
        project_id = str(uuid.uuid4())
        configuration_id = None
        configuration_stored = False
        try:
            if project_configuration is not None:
                if not isinstance(project_configuration, dict):
                    raise ValueError("project configuration must be an object")
                bound_configuration = copy.deepcopy(project_configuration)
                bound_configuration["project_id"] = project_id
                bound_configuration["tenant_id"] = tenant_id
                stored_configuration = await self.storage.insert_project_configuration(
                    bound_configuration
                )
                configuration_id = str(
                    stored_configuration.get("configuration_id") or ""
                ).strip()
                configuration_stored = True

            normalized_run_config = await self._load_run_config(
                project_id,
                run_config_id,
                tenant_id=tenant_id,
            )
            await self._require_pinned_run_config(run_config_id)

            approval_mode = self._resolve_approval_mode(approval_mode, normalized_run_config)

            print(f"🚀 Starting project with approval_mode={approval_mode}")

            # Resolve and validate before title generation or run persistence so a
            # bad project/run override cannot leave partially-created state.
            resolved_pool = await self._resolve_agent_pool_for_project(
                agent_pool,
                tenant_id,
                project={
                    "project_id": project_id,
                    "tenant_id": tenant_id,
                    "configuration_id": configuration_id,
                },
            )
            effective_agent_model_params = await self.validate_effective_agent_model_params(
                resolved_pool,
                run_config=normalized_run_config,
                project_model=model_override,
                force_project_model=force_model,
                project_reasoning_effort=reasoning_effort,
                project_temperature=temperature,
            )
            for agent_id, effective in effective_agent_model_params.items():
                logger.info(
                    "[MODEL_PARAMS] project_id=%s agent=%s model=%s temperature=%s "
                    "reasoning_effort=%s sources=%s",
                    project_id,
                    agent_id,
                    effective.model,
                    effective.temperature,
                    effective.reasoning_effort,
                    effective.sources,
                )

            project_title = await self.generate_project_title(
                user_prompt,
                api_key_override=api_key_override,
                fallback_models_override=fallback_models_override,
                run_config=normalized_run_config,
                base_model=model_override,
                force_model=force_model,
            )
            # Title LLM is the wide DELETE window: pin must still resolve before
            # create_run / active_projects, or we persist an orphan UUID.
            await self._require_pinned_run_config(run_config_id)
            run_id = str(uuid.uuid4())
            quota_storage = isinstance(self.storage, MongoStorageBackend)
            if quota_storage:
                await self.storage.acquire_project_slot(
                    project_id, run_id, tenant_id=tenant_id
                )
        except BaseException:
            if configuration_stored:
                await self._delete_project_configuration_after_failed_start(project_id)
            raise

        # Create the run BEFORE the shared context: the runner reads run_id
        # from the context (not the project dict), and without it the tool
        # ledger is off for the whole run — ask_human can't park.
        try:
            try:
                await self.storage.create_run(
                    project_id=project_id,
                    run_id=run_id,
                    parent_run_id=None,
                    forked_from_conversation_index=None,
                    spend_limit_usd=normalized_run_config.get("spend_limit_usd"),
                )
                await self.storage.update_run_status(run_id, "running")
                if isinstance(self.storage, MongoStorageBackend):
                    await self.storage.stamp_run_backend_boot_id(
                        run_id, get_backend_boot_id()
                    )
            except Exception as e:
                # A project without a run doc can't journal tool calls or park
                # human questions — fail the start honestly instead of running
                # in a silently degraded mode.
                raise RuntimeError(
                    f"Cannot start project {project_id}: run creation failed: {e}"
                ) from e
            if quota_storage:
                await ProjectSlots(self.storage).reservation(
                    project_id, run_id, None, tenant_id=tenant_id
                )

            # Pin must still resolve before initialize upserts project/context/messages.
            try:
                await self._require_pinned_run_config(run_config_id)
            except LookupError:
                await self._abandon_unregistered_start(project_id=project_id, run_id=run_id)
                raise

            shared_context = SharedContext(
                project_id,
                self.storage,
                run_id=run_id,
                message_store=self.message_store,
                run_config=normalized_run_config,
            )
            await shared_context.initialize(user_prompt)
            # Validation can omit an inherited effort that is incompatible with a
            # project-forced model. Keep that resolved value on the project context
            # so agent runners never reconstruct and send the stale value.
            setattr(
                shared_context,
                "_effective_agent_model_params",
                effective_agent_model_params,
            )

            if api_key_override:
                setattr(shared_context, "_ephemeral_api_key", api_key_override)
            if explicit_bifrost_key:
                setattr(shared_context, "_ephemeral_bifrost_key", explicit_bifrost_key)
            if fallback_models_override is not None:
                setattr(shared_context, "_ephemeral_fallback_models", fallback_models_override)

            # Run configuration models normally take priority during resolution,
            # unless `force_model=True` — then the user-selected model wins.
            if model_override:
                setattr(shared_context, "_model_override", model_override)
            if force_model and model_override:
                setattr(shared_context, "_force_model_override", True)
            # Project-level reasoning effort beats per-agent static config.
            if reasoning_effort:
                setattr(shared_context, "_reasoning_effort_override", reasoning_effort)
            if temperature is not None:
                setattr(shared_context, "_temperature_override", temperature)
            if tenant_id:
                setattr(shared_context, "_tenant_id", tenant_id)

            token = CancellationToken()
            project_agents = self.create_project_agents(
                project_id, shared_context, token, resolved_pool
            )

            # create_run / initialize also await; DELETE still cannot see this
            # project until it is in active_projects — re-check the pin here.
            try:
                await self._require_pinned_run_config(run_config_id)
            except LookupError:
                await self._abandon_unregistered_start(project_id=project_id, run_id=run_id)
                raise

            self.active_projects[project_id] = {
                "project_id": project_id,
                "run_id": run_id,
                "user_prompt": user_prompt,
                "title": project_title,
                "shared_context": shared_context,
                "status": "initialized",
                "created_at": datetime.utcnow().isoformat(),
                "current_phase": "requirements",
                "approval_mode": approval_mode,
                "api_key_override": api_key_override,
                "model_id": model_override,
                "force_model": bool(force_model and model_override),
                "reasoning_effort": reasoning_effort,
                "temperature": temperature,
                "workflow_id": workflow_id,
                "configuration_id": configuration_id,
                "tenant_id": tenant_id,
                "run_config_id": run_config_id,
                "llm_connection_identity": llm_connection_identity,
                "agents": project_agents,
                "resolved_agent_pool": resolved_pool,
                "token": token
            }

            if self.container_manager and self.container_manager.enabled:
                try:
                    container_info = await self.container_manager.get_or_create_container(project_id)
                    env_id = container_info.get("environment_id") if isinstance(container_info, dict) else None
                    repo_path = container_info.get("repo_path") if isinstance(container_info, dict) else None

                    try:
                        await self.storage.save_container_log(project_id, "created", container_info or {})
                    except Exception:
                        pass

                    await self.event_emitter.emit(EventSchema.CONTAINER_CREATED, run_id, {
                        "project_id": project_id,
                        "branch": f"AppFactory-{project_id}",
                        "environment_id": env_id,
                        "repo_path": repo_path,
                    })

                    if not env_id:
                        self.active_projects[project_id]["status"] = "failed"
                        await self.storage.save_project(
                            project_id,
                            self.active_projects[project_id],
                            actor_id=created_by,
                        )
                        await self.event_emitter.emit(EventSchema.PROJECT_FAILED, run_id, {
                            "project_id": project_id,
                            "error": "Container created event returned null environment_id"
                        })
                        if quota_storage:
                            await self.storage.release_project_slot(
                                project_id, run_id, tenant_id=tenant_id
                            )
                        return project_id
                except Exception as e:
                    print(f"⚠️  Container creation failed: {e}. Falling back to simulation.")

            # The first save of the project fields is the only one that records its author.
            await self._sync_project_to_db(project_id, actor_id=created_by)

            if quota_storage:
                await ProjectSlots(self.storage).reservation(
                    project_id, run_id, None, tenant_id=tenant_id
                )

            await self.event_emitter.emit(EventSchema.PROJECT_STARTED, run_id, {
                "project_id": project_id,
                "user_prompt": user_prompt
            })

            return project_id
        except BaseException:
            self.active_projects.pop(project_id, None)
            if configuration_stored:
                await self._delete_project_configuration_after_failed_start(project_id)
            if quota_storage:
                await self.storage.release_project_slot(project_id, run_id, tenant_id=tenant_id)
            raise

    async def cancel_project(
        self,
        project_id: str,
        reason: str = "Cancelled by user",
        *,
        already_locked: bool = False,
        event_payload: dict | None = None,
        resume_blocked_reason: str | None = None,
        expected_run_id: str | None = None,
    ):
        """Cancel a running project.

        ``already_locked=True`` when the caller already holds ``get_lock(project_id)``
        (e.g. revert paths) — asyncio.Lock is not reentrant.
        """
        if already_locked:
            await self._cancel_project_unlocked(
                project_id,
                reason,
                event_payload=event_payload,
                resume_blocked_reason=resume_blocked_reason,
                expected_run_id=expected_run_id,
            )
            return
        async with self.get_lock(project_id):
            await self._cancel_project_unlocked(
                project_id,
                reason,
                event_payload=event_payload,
                resume_blocked_reason=resume_blocked_reason,
                expected_run_id=expected_run_id,
            )

    async def request_spend_stop(
        self,
        project_id: str,
        *,
        limit_usd,
        known_usd,
        unknown_count: int = 0,
        run_id: str | None = None,
        cancel_project=None,
    ) -> None:
        """Sets local cancel flags and returns; durable cancel runs in the background via ``cancel_project``."""
        proj = self.active_projects.get(project_id)
        if not proj:
            return
        if run_id and proj.get("run_id") != run_id:
            return

        expected_run_id = run_id or proj.get("run_id")
        if not expected_run_id:
            return
        latch = proj.get("_spend_stop_requested")
        if latch and latch == expected_run_id:
            return

        # Claim before any await so parallel notify cannot double-schedule.
        # Owner is this request's Event: only that request may clear its latch.
        proj["_spend_stop_requested"] = expected_run_id
        decided = asyncio.Event()
        proj["_spend_stop_decided"] = decided
        proj["_spend_stop_owner"] = decided
        started = False

        def _clear_own_latch(target) -> None:
            if target is not None and target.get("_spend_stop_owner") is decided:
                target.pop("_spend_stop_requested", None)
                target.pop("_spend_stop_owner", None)

        try:
            try:
                active = await self.storage.get_active_run(project_id)
            except Exception:
                logger.warning(
                    "[SPEND_LIMIT] project_id=%s run_id=%s — active run read failed; skip spend stop",
                    project_id,
                    expected_run_id,
                )
                return
            if not isinstance(active, dict):
                logger.warning(
                    "[SPEND_LIMIT] project_id=%s — no active run; skip spend stop",
                    project_id,
                )
                return
            active_run_id = active.get("run_id")
            if active_run_id != expected_run_id:
                logger.warning(
                    "[SPEND_LIMIT] project_id=%s expected_run=%s active_run=%s — skip spend stop",
                    project_id,
                    expected_run_id,
                    active_run_id,
                )
                return
            if active.get("run_status") in TERMINAL_PROJECT_STATUSES:
                logger.warning(
                    "[SPEND_LIMIT] project_id=%s run_id=%s status=%s — skip spend stop on terminal run",
                    project_id,
                    active_run_id,
                    active.get("run_status"),
                )
                return
            if proj.get("run_id") != expected_run_id:
                logger.warning(
                    "[SPEND_LIMIT] project_id=%s expected_run=%s mem_run=%s — skip flags after active run read",
                    project_id,
                    expected_run_id,
                    proj.get("run_id"),
                )
                return
            if proj.get("_spend_stop_owner") is not decided:
                return

            already_local = bool(proj.get("cancelled"))
            if not already_local:
                proj["cancelled"] = True
                try:
                    sc = proj.get("shared_context")
                    if sc is not None:
                        setattr(sc, "_cancelled", True)
                except Exception:
                    pass
                try:
                    token = proj.get("token")
                    if token:
                        token.cancel()
                except Exception:
                    pass
            from api.services.spend_summary import finite_float_or_none

            payload = {
                "project_id": project_id,
                "reason": "spend_limit",
                "limit": finite_float_or_none(limit_usd),
                "known": finite_float_or_none(known_usd),
                "unknown_count": int(unknown_count),
            }
            cancel = cancel_project or self.cancel_project

            async def _run_cancel() -> None:
                attempts = 1 + len(_SPEND_STOP_RETRY_DELAYS)
                for attempt in range(attempts):
                    if attempt > 0:
                        await asyncio.sleep(_SPEND_STOP_RETRY_DELAYS[attempt - 1])
                    current = self.active_projects.get(project_id)
                    if current is None:
                        return
                    if current.get("_spend_stop_owner") is not decided:
                        return
                    if current.get("run_id") != expected_run_id:
                        logger.warning(
                            "[SPEND_LIMIT] project_id=%s latch_run=%s current_run=%s — abandon spend stop after run switch",
                            project_id,
                            expected_run_id,
                            current.get("run_id"),
                        )
                        _clear_own_latch(current)
                        return
                    try:
                        await cancel(
                            project_id,
                            "spend_limit",
                            event_payload=payload,
                            resume_blocked_reason="spend_limit",
                            expected_run_id=expected_run_id,
                        )
                        return
                    except TerminalTransitionConflict:
                        logger.warning(
                            "[SPEND_LIMIT] project_id=%s — durable cancel lost a terminal race",
                            project_id,
                        )
                        _clear_own_latch(self.active_projects.get(project_id))
                        return
                    except Exception:
                        logger.exception(
                            "[SPEND_LIMIT] project_id=%s attempt=%s/%s — background cancel_project failed",
                            project_id,
                            attempt + 1,
                            attempts,
                        )
                logger.error(
                    "[SPEND_LIMIT] project_id=%s — durable spend-stop gave up after %s failures",
                    project_id,
                    attempts,
                )
                _clear_own_latch(self.active_projects.get(project_id))

            asyncio.create_task(_run_cancel())
            started = True
        finally:
            decided.set()
            if proj.get("_spend_stop_decided") is decided:
                proj.pop("_spend_stop_decided", None)
            if not started:
                _clear_own_latch(proj)

    async def wait_for_spend_stop_decision(
        self, project_id: str, run_id: str | None, timeout: float
    ) -> None:
        proj = self.active_projects.get(project_id)
        if not proj or not run_id:
            return
        if proj.get("_spend_stop_requested") != run_id:
            return
        event = proj.get("_spend_stop_decided")
        if event is None:
            return
        try:
            await asyncio.wait_for(event.wait(), timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "[SPEND_LIMIT] project_id=%s run_id=%s — decision wait timed out",
                project_id,
                run_id,
            )

    async def _cancel_project_unlocked(
        self,
        project_id: str,
        reason: str,
        *,
        event_payload: dict | None = None,
        resume_blocked_reason: str | None = None,
        expected_run_id: str | None = None,
    ):
        """Cancel body; caller must own the project lock (or accept races)."""
        payload = event_payload or {"project_id": project_id, "reason": reason}
        proj = self.active_projects.get(project_id)
        if expected_run_id is not None:
            mem_run = proj.get("run_id") if isinstance(proj, dict) else None
            if mem_run != expected_run_id:
                logger.warning(
                    "[SPEND_LIMIT] project_id=%s expected_run=%s mem_run=%s — skip durable cancel",
                    project_id,
                    expected_run_id,
                    mem_run,
                )
                raise TerminalTransitionConflict("Active run changed before spend stop")
            durable_run = await self.storage.get_active_run(project_id)
            active_run = durable_run.get("run_id") if isinstance(durable_run, dict) else None
            if active_run != expected_run_id:
                logger.warning(
                    "[SPEND_LIMIT] project_id=%s expected_run=%s active_run=%s — skip durable cancel",
                    project_id,
                    expected_run_id,
                    active_run,
                )
                raise TerminalTransitionConflict("Active run changed before spend stop")
        if not proj:
            await self._close_unloaded_project(
                project_id,
                reason,
                event_payload=payload,
                resume_blocked_reason=resume_blocked_reason,
            )
            return

        run_id = proj.get("run_id")
        finish_attempt = getattr(self.storage, "finish_terminal_attempt", None)
        if run_id and inspect.iscoroutinefunction(finish_attempt):
            durable_project = await self.storage.load_project(project_id)
            durable_run = await self.storage.get_active_run(project_id)
            if not durable_project or not durable_run:
                raise TerminalTransitionConflict("Project or active run is missing before cancellation")
            if durable_run.get("run_id") != run_id:
                raise TerminalTransitionConflict("Active run changed before cancellation")
            if durable_project.get("status") in ("completed", "failed") or durable_run.get(
                "run_status"
            ) in ("completed", "failed"):
                raise TerminalTransitionConflict("Project already reached a terminal outcome")

        await self.event_emitter.emit(EventSchema.PROJECT_STOPPING, proj.get("run_id"), payload)

        sc = proj.get("shared_context")
        try:
            if sc is not None:
                setattr(sc, "_cancelled", True)
        except Exception:
            pass
        
        # Fire per-project cancellation token
        try:
            token = proj.get("token")
            if token:
                token.cancel()
        except Exception:
            pass
        
        task = self.project_tasks.get(project_id)
        if task and not task.done():
            try:
                mark_workflow_task_explicit_cancel(task)
                task.cancel()
            except Exception:
                pass
        ensure_attempt = getattr(self.storage, "ensure_terminal_attempt", None)
        if run_id and inspect.iscoroutinefunction(finish_attempt):
            ref = task_attempt(task) if task is not None else None
            if ref is not None and (ref.project_id, ref.run_id) == (project_id, run_id):
                attempt_id = ref.attempt_id
            else:
                attempt_id = await ensure_attempt(project_id, run_id)
            receipt = await finish_attempt(
                project_id,
                run_id,
                attempt_id,
                "cancelled",
                phase=proj.get("current_phase") or "requirements",
                reason=reason,
                event_payload=payload,
                resume_blocked_reason=resume_blocked_reason,
            )
            if receipt.get("current_attempt") is False:
                raise TerminalTransitionConflict("Cancellation attempt has been superseded")
            proj["status"] = "cancelled"
            proj["cancelled"] = True
            await self.event_emitter.publish_existing(receipt["event"])
            return

        proj["status"] = "cancelled"
        proj["cancelled"] = True
        
        await self.storage.save_project(project_id, {
            "user_prompt": proj.get("user_prompt", ""),
            "title": proj.get("title", "Untitled Project"),
            "status": "cancelled",
            "current_phase": proj.get("current_phase"),
            "approval_mode": proj.get("approval_mode", "human"),
            "workflow_id": proj.get("workflow_id"),
            "run_config_id": proj.get("run_config_id"),
            "tenant_id": proj.get("tenant_id"),
            "llm_connection_identity": proj.get("llm_connection_identity"),
            "created_at": proj.get("created_at"),
            "metadata": {"phase": proj.get("current_phase")},
        })
        
        # Also update run status (State Simplification 2.4.1)
        if run_id:
            try:
                await self.storage.update_run_status(run_id, "cancelled")
            except Exception as e:
                logger.warning(f"Failed to update run status on cancel: {e}")
        
        await self.event_emitter.emit(EventSchema.PROJECT_STOPPED, proj.get("run_id"), payload)

    async def stop_for_revert(self, project_id: str) -> None:
        proj = self.active_projects.get(project_id)
        if not proj:
            return
        sc = proj.get("shared_context")
        if sc is not None:
            sc._cancelled = True
        token = proj.get("token")
        if token is not None:
            token.cancel()
        task = self.project_tasks.get(project_id)
        if task is not None and not task.done():
            mark_workflow_task_explicit_cancel(task)
            task.cancel()

    async def _close_unloaded_project(
        self,
        project_id: str,
        reason: str,
        *,
        event_payload: dict | None = None,
        resume_blocked_reason: str | None = None,
    ) -> None:
        """Nothing has loaded the project since the backend restarted, so there is no run to
        stop: the cancel is recorded in storage the way a finished run is."""
        payload = event_payload or {"project_id": project_id, "reason": reason}
        doc = await self.storage.load_project(project_id)
        if not doc or doc.get("status") in TERMINAL_PROJECT_STATUSES:
            return
        logger.info(
            "[CANCEL] project_id=%s status=%s — not loaded since restart, closing in storage",
            project_id,
            doc.get("status"),
        )
        run_id = ((await self.storage.get_active_run(project_id)) or {}).get("run_id")
        finish_attempt = getattr(self.storage, "finish_terminal_attempt", None)
        if run_id and inspect.iscoroutinefunction(finish_attempt):
            attempt_id = await self.storage.ensure_terminal_attempt(project_id, run_id)
            receipt = await finish_attempt(
                project_id,
                run_id,
                attempt_id,
                "cancelled",
                phase=doc.get("current_phase") or "requirements",
                reason=reason,
                event_payload=payload,
                resume_blocked_reason=resume_blocked_reason,
            )
            if receipt.get("current_attempt") is False:
                raise TerminalTransitionConflict("Cancellation attempt has been superseded")
            await self.event_emitter.publish_existing(receipt["event"])
        elif not (run_id and await self._persist_terminal_status(project_id, "cancelled", run_id=run_id)):
            await self.storage.save_project(project_id, {**doc, "status": "cancelled"})
        if self.message_store is not None:
            try:
                await self.message_store.cancel_pending_approvals_for_project(project_id)
            except Exception as exc:
                logger.warning(
                    "[CANCEL] project_id=%s cancel pending approvals err=%s", project_id, exc
                )
        # project_stopped must carry a run id, and a project that never got a run has none.
        if run_id and not inspect.iscoroutinefunction(finish_attempt):
            await self.event_emitter.emit(EventSchema.PROJECT_STOPPED, run_id, payload)

    async def wait_for_task_completion(self, project_id: str, timeout: float = 10.0) -> bool:
        """Wait for the active workflow task to stop after cancellation."""
        task = self.project_tasks.get(project_id)
        if not task:
            logger.info("[EXECUTE] project_id=%s - no workflow task to await", project_id)
            return True
        if task.done():
            return True

        logger.info(
            "[EXECUTE] project_id=%s - waiting for workflow task to stop (timeout=%ss)",
            project_id,
            timeout,
        )
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            return True
        except asyncio.CancelledError:
            if task.done():
                logger.info("[EXECUTE] project_id=%s - workflow task stopped via cancellation", project_id)
                return True
            raise
        except asyncio.TimeoutError:
            logger.warning(
                "[EXECUTE] project_id=%s - workflow task did not stop within %ss",
                project_id,
                timeout,
            )
            return False
        except Exception as e:
            logger.warning(
                "[EXECUTE] project_id=%s - workflow task ended with error while stopping: %s",
                project_id,
                e,
            )
            return True

    async def recover_state_from_db(self, agent_pool: List[Any]):
        """
        Recover running projects and pending approvals from MongoDB.
        
        Call this on server startup to restore state after restart.
        """
        logger.info("🔄 Recovering state from MongoDB...")
        
        # Recover running projects
        running_projects = await self.storage.find_running_projects()
        logger.info(f"Found {len(running_projects)} running projects")
        
        for proj_data in running_projects:
            project_id = proj_data["project_id"]
            try:
                normalized_run_config = await self._load_run_config(
                    project_id,
                    proj_data.get("run_config_id"),
                    tenant_id=proj_data.get("tenant_id"),
                )
            except LookupError as exc:
                logger.error(
                    "[RUN_CONFIG] project_id=%s — skipping recover; dead pin: %s",
                    project_id,
                    exc,
                )
                continue
            active_run = await self.storage.get_active_run(project_id)
            active_run_id = (active_run or {}).get("run_id")
            if not active_run_id:
                logger.error(
                    "❌ recover_state: project %s is 'running' but has no active run — "
                    "skipping recovery instead of loading it with a dead tool ledger",
                    project_id,
                )
                continue
            shared_context = SharedContext(
                project_id,
                self.storage,
                run_id=active_run_id,
                message_store=self.message_store,
                run_config=normalized_run_config,
            )
            await shared_context.load_from_db()

            selected_model = self._get_project_model_id(proj_data)
            force_model_flag = bool(proj_data.get("force_model")) and bool(selected_model)
            reasoning_effort = proj_data.get("reasoning_effort")
            temperature = proj_data.get("temperature")
            if selected_model:
                setattr(shared_context, "_model_override", selected_model)
            if force_model_flag:
                setattr(shared_context, "_force_model_override", True)
            if reasoning_effort:
                setattr(shared_context, "_reasoning_effort_override", reasoning_effort)
            if temperature is not None:
                setattr(shared_context, "_temperature_override", temperature)
            if proj_data.get("tenant_id"):
                setattr(shared_context, "_tenant_id", proj_data.get("tenant_id"))

            # Restore to active_projects
            token = CancellationToken()
            self.active_projects[project_id] = {
                "project_id": project_id,
                "user_prompt": proj_data.get("user_prompt", ""),
                "title": proj_data.get("title", "Untitled Project"),
                "shared_context": shared_context,
                "run_id": shared_context.run_id,
                "status": proj_data.get("status", "running"),
                "created_at": proj_data.get("created_at"),
                "current_phase": proj_data.get("current_phase", "requirements"),
                "approval_mode": proj_data.get("approval_mode", "human"),
                "model_id": selected_model,
                "force_model": force_model_flag,
                "reasoning_effort": reasoning_effort,
                "temperature": temperature,
                "workflow_id": proj_data.get("workflow_id"),
                "configuration_id": proj_data.get("configuration_id"),
                "run_config_id": proj_data.get("run_config_id"),
                "tenant_id": proj_data.get("tenant_id"),
                "llm_connection_identity": proj_data.get("llm_connection_identity"),
                "token": token
            }

            # Create per-project agents
            try:
                resolved_pool = await self._resolve_agent_pool_for_project(
                    agent_pool,
                    proj_data.get("tenant_id"),
                    project=self.active_projects[project_id],
                )
            except ProjectConfigurationMissingError as exc:
                logger.warning(
                    "[ENGINE] project_id=%s source=project — %s",
                    project_id,
                    exc,
                )
                try:
                    await self.update_project_status(project_id, "failed")
                except Exception:
                    logger.exception(
                        "[ENGINE] project_id=%s source=project — failed to mark the project failed",
                        project_id,
                    )
                # Left in active_projects without agents, the project would later
                # run on the orchestrator's global pool.
                self.active_projects.pop(project_id, None)
                continue
            self.active_projects[project_id]["resolved_agent_pool"] = resolved_pool
            await self._restore_effective_agent_model_params(project_id)
            self.active_projects[project_id]["agents"] = self.create_project_agents(
                project_id, shared_context, token, resolved_pool
            )
            
            logger.info(f"✅ Recovered project: {project_id} (phase: {proj_data.get('current_phase')})")
        
        logger.info(f"🎉 State recovery complete: {len(self.active_projects)} projects")
        return len(self.active_projects)
    
    def get_project(self, project_id: str) -> Optional[Dict]:
        """Get an active project by ID."""
        return self.active_projects.get(project_id)

    def reassign_active_run_config_ids(
        self,
        *,
        from_ids: list[str] | set[str],
        to_run_config_id: str | None,
        tenant_id: str | None = None,
    ) -> int:
        """Rewrite in-memory run_config_id so later DB sync does not undo Mongo reassign.

        Empty ``to_run_config_id`` clears the pin (standalone config deleted with
        no system twin to retarget onto).
        """
        from_set = {str(item).strip() for item in from_ids if str(item or "").strip()}
        if not from_set:
            return 0
        clear = to_run_config_id is None or str(to_run_config_id).strip() == ""
        to_id = None if clear else str(to_run_config_id).strip()
        if not clear and not to_id:
            return 0
        tid = str(tenant_id or "").strip()
        count = 0
        for proj in self.active_projects.values():
            current = str(proj.get("run_config_id") or "").strip()
            if current not in from_set:
                continue
            if tid and str(proj.get("tenant_id") or "").strip() != tid:
                continue
            proj["run_config_id"] = to_id
            count += 1
        return count
    
    async def load_project_to_active(self, project_id: str, agent_pool: List[Any]) -> Optional[Dict]:
        """
        Load a single project from DB into active_projects.
        
        Used for lazy loading when a project isn't in memory.
        """
        proj_data = await self.storage.load_project(project_id)
        if not proj_data:
            return None
        normalized_run_config = await self._load_run_config(
            project_id,
            proj_data.get("run_config_id"),
            tenant_id=proj_data.get("tenant_id"),
        )

        # Reconstruct SharedContext on the project's active run. No active run
        # means the project cannot journal tool calls or park human questions:
        # fail the load loudly — callers surface it as a failed request — never
        # hand back a context with the ledger silently off.
        active_run = await self.storage.get_active_run(project_id)
        active_run_id = (active_run or {}).get("run_id")
        if not active_run_id:
            logger.error(
                "load_project_to_active: project %s has no active run — refusing to load",
                project_id,
            )
            raise RuntimeError(f"project {project_id} has no active run — cannot load it")
        shared_context = SharedContext(
            project_id,
            self.storage,
            run_id=active_run_id,
            message_store=self.message_store,
            run_config=normalized_run_config,
        )
        await shared_context.load_from_db()

        selected_model = self._get_project_model_id(proj_data)
        force_model_flag = bool(proj_data.get("force_model")) and bool(selected_model)
        reasoning_effort = proj_data.get("reasoning_effort")
        temperature = proj_data.get("temperature")
        if selected_model:
            setattr(shared_context, "_model_override", selected_model)
        if force_model_flag:
            setattr(shared_context, "_force_model_override", True)
        if reasoning_effort:
            setattr(shared_context, "_reasoning_effort_override", reasoning_effort)
        if temperature is not None:
            setattr(shared_context, "_temperature_override", temperature)
        if proj_data.get("tenant_id"):
            setattr(shared_context, "_tenant_id", proj_data.get("tenant_id"))

        # Restore to active_projects
        token = CancellationToken()
        self.active_projects[project_id] = {
            "project_id": project_id,
            "user_prompt": proj_data.get("user_prompt", ""),
            "title": proj_data.get("title", "Untitled Project"),
            "shared_context": shared_context,
            "run_id": shared_context.run_id,
            "status": proj_data.get("status", "initialized"),
            "created_at": proj_data.get("created_at"),
            "current_phase": proj_data.get("current_phase", "requirements"),
            "approval_mode": proj_data.get("approval_mode", "human"),
            "model_id": selected_model,
            "force_model": force_model_flag,
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "workflow_id": proj_data.get("workflow_id"),
            "configuration_id": proj_data.get("configuration_id"),
            "run_config_id": proj_data.get("run_config_id"),
            "tenant_id": proj_data.get("tenant_id"),
            "llm_connection_identity": proj_data.get("llm_connection_identity"),
            "token": token,
            "_reconstructed": True
        }
        
        self.active_projects[project_id]["resolved_agent_pool"] = await self._resolve_agent_pool_for_project(
            agent_pool,
            proj_data.get("tenant_id"),
            project=self.active_projects[project_id],
        )
        await self._restore_effective_agent_model_params(project_id)
        self.active_projects[project_id]["agents"] = self.create_project_agents(
            project_id,
            shared_context,
            token,
            self.active_projects[project_id]["resolved_agent_pool"],
        )
        
        logger.info(f"✅ Loaded project to active: {project_id}")
        return self.active_projects[project_id]
    
    def get_lock(self, project_id: str) -> asyncio.Lock:
        """Get or create a lock for a project."""
        return self.project_locks.setdefault(project_id, asyncio.Lock())

    def workflow_finalize_pending(self, project_id: str) -> bool:
        """True while a workflow task done-callback is persisting abnormal terminal state."""
        return project_id in self._pending_workflow_finalizes
    
    # === State Sync Methods (Bulletproof Persistence) ===
    
    def _project_db_sync_payload(self, proj: dict) -> dict:
        return {
            "user_prompt": proj.get("user_prompt", ""),
            "title": proj.get("title", "Untitled Project"),
            "status": proj.get("status", "initialized"),
            "current_phase": proj.get("current_phase", "requirements"),
            "approval_mode": proj.get("approval_mode", "human"),
            "model_id": proj.get("model_id"),
            "force_model": bool(proj.get("force_model")),
            "reasoning_effort": proj.get("reasoning_effort"),
            "temperature": proj.get("temperature"),
            "workflow_id": proj.get("workflow_id"),
            "configuration_id": proj.get("configuration_id"),
            "run_config_id": proj.get("run_config_id"),
            "tenant_id": proj.get("tenant_id"),
            "llm_connection_identity": proj.get("llm_connection_identity"),
            "created_at": proj.get("created_at"),
            "metadata": {"phase": proj.get("current_phase")},
        }

    async def _run_config_pin_alive(self, pin: str) -> bool:
        store = self._get_run_config_store()
        if store is None:
            return True
        try:
            if hasattr(store, "canonical_project_run_config_id"):
                await store.canonical_project_run_config_id(pin)
                return True
            if hasattr(store, "get_config"):
                return await store.get_config(pin) is not None
        except LookupError:
            return False
        return True

    async def _heal_stale_run_config_pin(self, project_id: str, proj: dict) -> None:
        """Adopt Mongo's pin (or clear) when memory disagrees with a live reassign.

        Same-process DELETE reassign mutates this worker's memory; another replica
        only updates Mongo. Sync must not push a stale UUID — including while the
        override doc is still alive in the window between reassign and delete.
        """
        pin = str(proj.get("run_config_id") or "").strip()
        if not pin:
            return
        mongo_pin = None
        if hasattr(self.storage, "load_project"):
            try:
                existing = await self.storage.load_project(project_id)
            except Exception as exc:
                logger.warning(
                    "[RUN_CONFIG] project_id=%s stale_pin=%s — load_project for heal failed: %s",
                    project_id,
                    pin,
                    exc,
                )
                return
            mongo_pin = str((existing or {}).get("run_config_id") or "").strip() or None
        if mongo_pin and mongo_pin != pin and await self._run_config_pin_alive(mongo_pin):
            logger.warning(
                "[RUN_CONFIG] project_id=%s stale_pin=%s adopted_mongo_pin=%s — "
                "cross-worker DELETE reassign",
                project_id,
                pin,
                mongo_pin,
            )
            proj["run_config_id"] = mongo_pin
            return
        if await self._run_config_pin_alive(pin):
            return
        logger.warning(
            "[RUN_CONFIG] project_id=%s stale_pin=%s — clearing dead pin before sync",
            project_id,
            pin,
        )
        proj["run_config_id"] = None

    async def _reconcile_run_config_pin_from_mongo(
        self, project_id: str, proj: dict
    ) -> None:
        """Adopt a live Mongo pin when save refused an empty overwrite after heal-clear."""
        if not hasattr(self.storage, "load_project"):
            return
        try:
            existing = await self.storage.load_project(project_id)
        except Exception as exc:
            logger.warning(
                "[RUN_CONFIG] project_id=%s — reconcile load_project failed: %s",
                project_id,
                exc,
            )
            return
        mongo_pin = str((existing or {}).get("run_config_id") or "").strip() or None
        mem_pin = str(proj.get("run_config_id") or "").strip() or None
        if mongo_pin == mem_pin:
            return
        if not mongo_pin and mem_pin and not await self._run_config_pin_alive(mem_pin):
            logger.warning(
                "[RUN_CONFIG] project_id=%s mem_pin=%s — clearing dead pin; "
                "mongo pin was unset after delete",
                project_id,
                mem_pin,
            )
            proj["run_config_id"] = None
            return
        if mongo_pin and await self._run_config_pin_alive(mongo_pin):
            logger.warning(
                "[RUN_CONFIG] project_id=%s mem_pin=%s adopted_mongo_pin=%s — "
                "reconcile after sync",
                project_id,
                mem_pin,
                mongo_pin,
            )
            proj["run_config_id"] = mongo_pin

    async def _sync_project_to_db(
        self, project_id: str, actor_id: Optional[str] = None
    ) -> None:
        """
        Sync current in-memory project state to MongoDB.
        
        Called after every state mutation to ensure DB reflects memory.
        This is the core of bulletproof persistence - every change persists.
        """
        proj = self.active_projects.get(project_id)
        if not proj:
            return
        
        try:
            await self._heal_stale_run_config_pin(project_id, proj)
            payload = self._project_db_sync_payload(proj)
            await self.storage.save_project(project_id, payload, actor_id=actor_id)
            # DELETE override reassign can mutate memory during save_project I/O.
            # Re-persist if run_config_id drifted so a stale override UUID is not left in Mongo.
            live = self.active_projects.get(project_id)
            if live is not None and live.get("run_config_id") != payload.get(
                "run_config_id"
            ):
                await self.storage.save_project(
                    project_id,
                    self._project_db_sync_payload(live),
                    actor_id=actor_id,
                )
                live = self.active_projects.get(project_id) or live
            synced = live if live is not None else proj
            # save_project may have kept a live Mongo pin while heal cleared memory.
            await self._reconcile_run_config_pin_from_mongo(project_id, synced)
            logger.debug(
                f"Project {project_id} synced to DB: "
                f"status={synced.get('status')}, phase={synced.get('current_phase')}"
            )
        except Exception as e:
            logger.error(f"Failed to sync project {project_id} to DB: {e}")
    
    async def update_project_phase(self, project_id: str, phase: str) -> None:
        """
        Update project phase atomically (memory + DB + run).
        
        Use this instead of directly modifying active_projects[project_id]["current_phase"].
        """
        proj = self.active_projects.get(project_id)
        if not proj:
            logger.warning(f"Cannot update phase for unknown project: {project_id}")
            return
        
        old_phase = proj.get("current_phase")
        proj["current_phase"] = phase
        await self._sync_project_to_db(project_id)
        
        # Also update run phase (State Simplification 2.4.1)
        run_id = proj.get("run_id")
        if run_id:
            try:
                await self.storage.update_run_phase(run_id, phase)
                logger.debug(f"Run {run_id} phase updated: {phase}")
            except Exception as e:
                logger.warning(f"Failed to update run phase: {e}")
        
        logger.info(f"Project {project_id} phase: {old_phase} → {phase}")
    
    async def _persist_terminal_status(
        self,
        project_id: str,
        status: str,
        *,
        run_id: str | None = None,
    ) -> bool:
        """Atomic terminal project+run persist when storage supports it."""
        proj = self.active_projects.get(project_id)
        run_id = run_id or (proj.get("run_id") if proj else None)
        if not run_id:
            return False
        if isinstance(self.storage, MongoStorageBackend):
            ok = await self.storage.transition_project_run_terminal(
                project_id,
                run_id,
                status,
            )
            if ok and proj:
                proj["status"] = status
                await self._sync_project_to_db(project_id)
            return ok
        try:
            await self.storage.update_run_status(run_id, status)
        except Exception as exc:
            logger.warning(
                "[WORKFLOW_TASK] project_id=%s terminal fallback run status err=%s",
                project_id,
                exc,
            )
            return False
        try:
            if proj:
                await self.storage.save_project(project_id, {
                    "user_prompt": proj.get("user_prompt", ""),
                    "title": proj.get("title", "Untitled Project"),
                    "status": status,
                    "current_phase": proj.get("current_phase", "requirements"),
                    "approval_mode": proj.get("approval_mode", "human"),
                    "model_id": proj.get("model_id"),
                    "force_model": bool(proj.get("force_model")),
                    "reasoning_effort": proj.get("reasoning_effort"),
                    "temperature": proj.get("temperature"),
                    "workflow_id": proj.get("workflow_id"),
                    "run_config_id": proj.get("run_config_id"),
                    "tenant_id": proj.get("tenant_id"),
                    "created_at": proj.get("created_at"),
                    "metadata": {"phase": proj.get("current_phase")},
                })
            else:
                doc = await self.storage.load_project(project_id)
                if not doc:
                    return False
                payload = dict(doc)
                payload["status"] = status
                await self.storage.save_project(project_id, payload)
        except Exception as exc:
            logger.warning(
                "[WORKFLOW_TASK] project_id=%s terminal fallback project save err=%s",
                project_id,
                exc,
            )
        if await self._durable_terminal_pair(project_id, run_id, status):
            if proj:
                proj["status"] = status
            return True
        return False

    async def update_project_status(self, project_id: str, status: str) -> None:
        """
        Update project status atomically (memory + DB + run).
        
        Use this instead of directly modifying active_projects[project_id]["status"].
        """
        proj = self.active_projects.get(project_id)
        if not proj:
            logger.warning(f"Cannot update status for unknown project: {project_id}")
            return
        
        old_status = proj.get("status")
        run_id = proj.get("run_id")
        finish_attempt = getattr(self.storage, "finish_terminal_attempt", None)
        if (
            status in TERMINAL_PROJECT_STATUSES
            and run_id
            and inspect.iscoroutinefunction(finish_attempt)
        ):
            attempt_id = await self.storage.ensure_terminal_attempt(project_id, run_id)
            phase = "completed" if status == "completed" else (
                proj.get("current_phase") or "requirements"
            )
            receipt = await finish_attempt(
                project_id,
                run_id,
                attempt_id,
                status,
                phase=phase,
                event_payload={"project_id": project_id},
            )
            if receipt.get("current_attempt") is False:
                raise TerminalTransitionConflict("Project attempt has been superseded")
            proj["status"] = status
            proj["current_phase"] = phase
            await self.event_emitter.publish_existing(receipt["event"])
            logger.info(
                "[FINALIZE] project_id=%s run_id=%s status=%s previous=%s committed",
                project_id,
                run_id,
                status,
                old_status,
            )
            return
        if status in TERMINAL_PROJECT_STATUSES and run_id:
            proj["status"] = status
            persisted = False
            if isinstance(self.storage, MongoStorageBackend):
                try:
                    persisted = await self.storage.transition_project_run_terminal(
                        project_id, run_id, status
                    )
                    if persisted:
                        await self._sync_project_to_db(project_id)
                except Exception as exc:
                    logger.warning(
                        "[WORKFLOW_TASK] project_id=%s terminal transition err=%s",
                        project_id,
                        exc,
                    )
            if not persisted:
                await self._sync_project_to_db(project_id)
                try:
                    await self.storage.update_run_status(run_id, status)
                except Exception as e:
                    logger.warning(f"Failed to update run status: {e}")
                # Both docs must match — project-only success is a split-brain.
                persisted = await self._durable_terminal_pair(
                    project_id, run_id, status
                )
            if not persisted:
                logger.warning(
                    "[WORKFLOW_TASK] project_id=%s terminal transition incomplete status=%s",
                    project_id,
                    status,
                )
            logger.info(f"Project {project_id} status: {old_status} → {status}")
            return

        proj["status"] = status
        await self._sync_project_to_db(project_id)
        
        # Also update run status (State Simplification 2.4.1)
        if run_id:
            try:
                await self.storage.update_run_status(run_id, status)
                logger.debug(f"Run {run_id} status updated: {status}")
            except Exception as e:
                logger.warning(f"Failed to update run status: {e}")
        
        logger.info(f"Project {project_id} status: {old_status} → {status}")
    
    async def _durable_project_status(self, project_id: str, expected: str) -> bool:
        """True when MongoDB project document carries expected status."""
        try:
            doc = await self.storage.load_project(project_id)
            return bool(doc and doc.get("status") == expected)
        except Exception as exc:
            logger.warning(
                "[WORKFLOW_TASK] project_id=%s durable status check failed: %s",
                project_id,
                exc,
            )
            return False

    async def _durable_terminal_pair(
        self, project_id: str, run_id: str | None, expected: str
    ) -> bool:
        """True when both project doc and the specific run doc are terminal."""
        if not run_id:
            return False
        if not await self._durable_project_status(project_id, expected):
            return False
        try:
            get_run = getattr(self.storage, "get_run", None)
            if callable(get_run):
                run = await get_run(run_id)
            else:
                run = await self.storage.get_active_run(project_id)
                if run and run.get("run_id") != run_id:
                    return False
            return bool(run and run.get("run_status") == expected)
        except Exception as exc:
            logger.warning(
                "[WORKFLOW_TASK] project_id=%s run_id=%s durable run status check failed: %s",
                project_id,
                run_id,
                exc,
            )
            return False
    
    def register_workflow_task(self, project_id: str, task: asyncio.Task):
        """Register a workflow task for a project."""
        self.project_tasks[project_id] = task

        def _on_done(completed: asyncio.Task) -> None:
            try:
                if self.project_tasks.get(project_id) is completed:
                    self.project_tasks.pop(project_id, None)
            except Exception:
                pass
            proj = self.active_projects.get(project_id) or {}
            try:
                outcome = classify_workflow_task_outcome(
                    completed,
                    project_cancelled=bool(proj.get("cancelled")),
                )
            except Exception as exc:
                logger.warning(
                    "[WORKFLOW_TASK] project_id=%s classify failed: %s",
                    project_id,
                    exc,
                )
                outcome = WorkflowTaskOutcome.UNEXPECTED_CANCEL
            task_name = ""
            try:
                task_name = completed.get_name()
            except Exception:
                pass
            logger.info(
                "[WORKFLOW_TASK] project_id=%s run_id=%s phase=%s outcome=%s task=%s",
                project_id,
                proj.get("run_id"),
                proj.get("current_phase"),
                outcome.value,
                task_name or "workflow",
            )
            if is_workflow_task_explicit_cancel(completed):
                logger.info(
                    "[WORKFLOW_TASK] project_id=%s explicit task cancel — skip abnormal finalize",
                    project_id,
                )
                return
            if outcome in (WorkflowTaskOutcome.SUCCESS, WorkflowTaskOutcome.EXPLICIT_CANCEL):
                return
            registered = self.project_tasks.get(project_id)
            if registered is not None and registered is not completed:
                logger.info(
                    "[WORKFLOW_TASK] project_id=%s stale task done — skip abnormal finalize",
                    project_id,
                )
                return
            # Capture epoch at schedule time; revert bumps it under reinstate_runtime.
            epoch_at_schedule = int(proj.get("workflow_epoch") or 0)
            self._pending_workflow_finalizes.add(project_id)
            from telemetry.tracer import create_task_with_context

            try:
                create_task_with_context(
                    self._finalize_abnormal_workflow_outcome(
                        project_id, outcome, completed, epoch_at_schedule
                    )
                )
            except Exception as _spawn_exc:
                logger.error(
                    "[WORKFLOW_TASK] project_id=%s failed to spawn finalize task: %s — releasing pending latch",
                    project_id,
                    _spawn_exc,
                )
                self._pending_workflow_finalizes.discard(project_id)

        task.add_done_callback(_on_done)

    async def _finalize_abnormal_workflow_outcome(
        self,
        project_id: str,
        outcome: WorkflowTaskOutcome,
        task: asyncio.Task,
        epoch_at_schedule: int = 0,
    ) -> None:
        """Persist failed terminal state for unexpected cancel or task exception."""
        guard_set = False
        try:
            async with self.get_lock(project_id):
                registered = self.project_tasks.get(project_id)
                if registered is not None and registered is not task:
                    logger.info(
                        "[WORKFLOW_TASK] project_id=%s stale task finalize skipped — "
                        "newer task registered",
                        project_id,
                    )
                    # Latch belongs to this done-callback; newer task is not finalizing.
                    guard_set = True
                    return

                proj = self.active_projects.get(project_id) or {}
                current_epoch = int(proj.get("workflow_epoch") or 0)
                if current_epoch != epoch_at_schedule:
                    logger.info(
                        "[WORKFLOW_TASK] project_id=%s stale epoch finalize skipped — "
                        "scheduled=%s current=%s (revert/resume advanced generation)",
                        project_id,
                        epoch_at_schedule,
                        current_epoch,
                    )
                    guard_set = True
                    return

                finish_attempt = getattr(self.storage, "finish_terminal_attempt", None)
                if inspect.iscoroutinefunction(finish_attempt):
                    guard_set = await self._finalize_abnormal_attempt(
                        project_id, outcome, task
                    )
                    return

                run_id = proj.get("run_id")
                if not run_id:
                    try:
                        active_run = await self.storage.get_active_run(project_id)
                        run_id = (active_run or {}).get("run_id")
                    except Exception as exc:
                        logger.warning(
                            "[WORKFLOW_TASK] project_id=%s active-run lookup before abnormal finalize: %s",
                            project_id,
                            exc,
                        )

                try:
                    _doc = await self.storage.load_project(project_id)
                    _durable_status = (_doc or {}).get("status")
                except Exception as _exc:
                    logger.warning(
                        "[WORKFLOW_TASK] project_id=%s durable status check failed: %s",
                        project_id,
                        _exc,
                    )
                    _durable_status = None
                if _durable_status in ("failed", "cancelled", "completed"):
                    in_mem = self.active_projects.get(project_id)
                    if in_mem and in_mem.get("status") != _durable_status:
                        in_mem["status"] = _durable_status
                    logger.info(
                        "[WORKFLOW_TASK] project_id=%s outcome=%s project doc already %s — skip",
                        project_id,
                        outcome.value,
                        _durable_status,
                    )
                    # Durable terminal is the guard — do not keep the in-memory latch.
                    guard_set = True
                    return

                # Stop may have won under the same lock (or left cancelled flags).
                # Never overwrite cancelled → failed.
                in_mem = self.active_projects.get(project_id) or {}
                if (
                    in_mem.get("cancelled")
                    or in_mem.get("status") == "cancelled"
                    or _durable_status == "cancelled"
                ):
                    logger.info(
                        "[WORKFLOW_TASK] project_id=%s outcome=%s already cancelled — skip failed",
                        project_id,
                        outcome.value,
                    )
                    guard_set = True
                    return

                if outcome == WorkflowTaskOutcome.UNEXPECTED_CANCEL:
                    error = UNEXPECTED_CANCEL_REASON
                    traceback_text = ""
                else:
                    exc = task.exception()
                    error = str(exc) if exc else "workflow_task_failed"
                    traceback_text = ""
                    if exc is not None:
                        import traceback

                        traceback_text = "".join(
                            traceback.format_exception(type(exc), exc, exc.__traceback__)
                        )

                persisted = False
                if project_id in self.active_projects:
                    try:
                        await self.update_project_status(project_id, "failed")
                        persisted = await self._durable_terminal_pair(
                            project_id, run_id, "failed"
                        )
                    except Exception as exc:
                        logger.error(
                            "[WORKFLOW_TASK] project_id=%s persist failed status err=%s",
                            project_id,
                            exc,
                        )
                else:
                    logger.warning(
                        "[WORKFLOW_TASK] project_id=%s not in active_projects — "
                        "abnormal finalize via storage fallback only",
                        project_id,
                    )

                if not persisted and run_id:
                    try:
                        persisted = await self._persist_terminal_status(
                            project_id,
                            "failed",
                            run_id=run_id,
                        )
                        if persisted:
                            logger.warning(
                                "[WORKFLOW_TASK] project_id=%s run_id=%s abnormal outcome "
                                "persisted via storage fallback",
                                project_id,
                                run_id,
                            )
                        else:
                            logger.error(
                                "[WORKFLOW_TASK] project_id=%s run_id=%s abnormal outcome "
                                "partial persist: terminal transition failed",
                                project_id,
                                run_id,
                            )
                    except Exception as exc:
                        logger.error(
                            "[WORKFLOW_TASK] project_id=%s storage fallback for abnormal "
                            "outcome failed: %s",
                            project_id,
                            exc,
                        )

                if persisted:
                    guard_set = True
                    if run_id:
                        try:
                            await self.storage.clear_run_resume_blocked(
                                run_id, preserve_a2a_unknown=True
                            )
                        except Exception as exc:
                            logger.warning(
                                "[WORKFLOW_TASK] project_id=%s clear resume_blocked err=%s",
                                project_id,
                                exc,
                            )
                    try:
                        await self.event_emitter.emit(
                            EventSchema.PROJECT_FAILED,
                            run_id,
                            {
                                "project_id": project_id,
                                "error": error,
                                "traceback": traceback_text,
                                "outcome": outcome.value,
                            },
                        )
                    except Exception as exc:
                        logger.error(
                            "[WORKFLOW_TASK] project_id=%s emit project_failed err=%s",
                            project_id,
                            exc,
                        )
                    if self.message_store is not None:
                        try:
                            await self.message_store.append_system_message(
                                project_id,
                                "error",
                                error,
                                run_id=run_id,
                                data={"outcome": outcome.value},
                            )
                        except Exception as exc:
                            logger.warning(
                                "[WORKFLOW_TASK] project_id=%s append failure chat message err=%s",
                                project_id,
                                exc,
                            )
                else:
                    if run_id:
                        try:
                            await self.storage.set_run_resume_blocked(
                                run_id, ABNORMAL_TERMINAL_RESUME_BLOCKED
                            )
                            guard_set = True
                            logger.warning(
                                "[WORKFLOW_TASK] project_id=%s run_id=%s abnormal outcome "
                                "persist failed — resume blocked on run doc",
                                project_id,
                                run_id,
                            )
                        except Exception as exc:
                            logger.error(
                                "[WORKFLOW_TASK] project_id=%s set resume_blocked err=%s",
                                project_id,
                                exc,
                            )
                    logger.error(
                        "[WORKFLOW_TASK] project_id=%s outcome=%s terminal state not persisted",
                        project_id,
                        outcome.value,
                    )
                    # ponytail: latch always released in finally; durable resume_blocked
                    # (if written) is the guard across process restart.
        finally:
            # Always drop the in-memory latch. An uncaught exception / CancelledError
            # before guard_set must not freeze resume/rehydrate until process restart.
            # Durable terminal / resume_blocked (when written) remain the real guards.
            self._pending_workflow_finalizes.discard(project_id)
            if not guard_set:
                logger.warning(
                    "[WORKFLOW_TASK] project_id=%s finalize ended without durable "
                    "terminal guard — latch released anyway",
                    project_id,
                )

    async def _finalize_abnormal_attempt(
        self, project_id: str, outcome: WorkflowTaskOutcome, task: asyncio.Task
    ) -> bool:
        ref = task_attempt(task)
        if ref is None:
            logger.error(
                "[FINALIZE] project_id=%s abnormal task has no bound terminal attempt",
                project_id,
            )
            run_id = (self.active_projects.get(project_id) or {}).get("run_id")
            if run_id:
                await self.storage.set_run_resume_blocked(
                    run_id, ABNORMAL_TERMINAL_RESUME_BLOCKED
                )
            return bool(run_id)

        if outcome == WorkflowTaskOutcome.UNEXPECTED_CANCEL:
            error = UNEXPECTED_CANCEL_REASON
            traceback_text = ""
        else:
            exc = task.exception()
            error = str(exc) if exc else "workflow_task_failed"
            if exc is not None:
                import traceback

                traceback_text = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
            else:
                traceback_text = ""
        project = self.active_projects.get(project_id) or {}
        try:
            receipt = await self.storage.finish_terminal_attempt(
                ref.project_id,
                ref.run_id,
                ref.attempt_id,
                "failed",
                phase=project.get("current_phase") or "requirements",
                reason=error,
                event_payload={
                    "project_id": project_id,
                    "error": error,
                    "traceback": traceback_text,
                    "outcome": outcome.value,
                },
            )
        except TerminalTransitionConflict:
            try:
                run = await self.storage.get_run(ref.run_id)
            except Exception:
                logger.exception(
                    "[FINALIZE] project_id=%s run_id=%s — attempt lookup failed",
                    project_id,
                    ref.run_id,
                )
                run = None
            if run and run.get("terminal_attempt_id") not in (None, ref.attempt_id):
                logger.info(
                    "[FINALIZE] project_id=%s run_id=%s attempt_id=%s stale abnormal outcome skipped",
                    project_id,
                    ref.run_id,
                    ref.attempt_id,
                )
                return True
            logger.error(
                "[FINALIZE] project_id=%s run_id=%s attempt_id=%s current terminal outcome conflicted",
                project_id,
                ref.run_id,
                ref.attempt_id,
            )
            return await self.storage.set_terminal_persistence_blocked(
                ref.project_id, ref.run_id, ref.attempt_id
            )
        except Exception as exc:
            logger.error(
                "[FINALIZE] project_id=%s run_id=%s attempt_id=%s persist failed: %s",
                project_id,
                ref.run_id,
                ref.attempt_id,
                exc,
            )
            return await self.storage.set_terminal_persistence_blocked(
                ref.project_id, ref.run_id, ref.attempt_id
            )

        if receipt.get("current_attempt") is False:
            logger.info(
                "[FINALIZE] project_id=%s run_id=%s attempt_id=%s historical receipt skipped",
                project_id,
                ref.run_id,
                ref.attempt_id,
            )
            return True
        if project:
            project["status"] = "failed"
        try:
            await self.event_emitter.publish_existing(receipt["event"])
        except Exception as exc:
            logger.error(
                "[FINALIZE] project_id=%s event publish failed: %s", project_id, exc
            )
        if self.message_store is not None:
            try:
                await self.message_store.append_system_message(
                    project_id,
                    "error",
                    error,
                    run_id=ref.run_id,
                    data={"outcome": outcome.value},
                )
            except Exception as exc:
                logger.warning(
                    "[FINALIZE] project_id=%s failure message write failed: %s",
                    project_id,
                    exc,
                )
        return True
