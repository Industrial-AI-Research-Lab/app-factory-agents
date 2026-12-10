from typing import Optional

from config.configuration_resolution import resolve_tenant_config_for_read


class WorkflowUnavailableError(RuntimeError):
    pass


async def resolve_project_workflow(
    storage, workflow_id: str, tenant_id: str
) -> Optional[dict]:
    """The workflow document the engine runs for a project: ``workflow_id`` may be a
    storage id or a wire name, and the tenant's own copy of a shared workflow wins.
    Returns None for a deleted workflow; nothing is seeded or substituted for it.
    """
    workflow = await storage.get_workflow_definition(
        workflow_id,
        tenant_id=tenant_id or None,
    )
    if not workflow:
        return None
    if tenant_id:
        workflow = await resolve_tenant_config_for_read(
            workflow,
            tenant_id=tenant_id,
            resolve_configuration=storage.resolve_workflow_definition,
        )
    return workflow
