from __future__ import annotations

from typing import Dict, List, Optional

from generation.adapter import WorkflowGeneratorAdapter
from generation.stub import StubWorkflowGeneratorAdapter

_stub = StubWorkflowGeneratorAdapter()
_ADAPTERS: Dict[str, WorkflowGeneratorAdapter] = {_stub.id: _stub}


def get_adapter(adapter_id: str) -> Optional[WorkflowGeneratorAdapter]:
    return _ADAPTERS.get(adapter_id)


def list_adapters() -> List[WorkflowGeneratorAdapter]:
    return list(_ADAPTERS.values())


def registered_adapter_ids() -> List[str]:
    return sorted(_ADAPTERS)
