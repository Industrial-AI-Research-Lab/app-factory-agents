import re
from collections.abc import Collection
from typing import Any

from storage.tool_value_store import (
    IDENTITY_FIELDS,
    ValueReferenceError,
    ValueReferenceStore,
)

_PATH_FIELD = re.compile(r"\.([^.\[\]]+)")


def _field_names(path: str) -> list[str]:
    fields = _PATH_FIELD.findall(path or "")
    if not fields:
        return []
    field = fields[-1]
    # An identity value keeps the reference of its first capture, which may
    # have been under the singular or the plural name of the same field.
    if field in IDENTITY_FIELDS:
        stem = field.removesuffix("s")
        return sorted(
            name for name in IDENTITY_FIELDS if name.removesuffix("s") == stem
        )
    return [field]


class ValueReferences:
    def __init__(
        self,
        store: ValueReferenceStore,
        *,
        fields: Collection[str] = (),
        item_fields: Collection[str] = (),
    ):
        self.store = store
        self.fields = frozenset(fields)
        self.item_fields = frozenset(item_fields)

    async def project(
        self,
        value: Any,
        *,
        provenance: dict | None = None,
        preserve_refs: bool = False,
    ) -> Any:
        return await self._project(value, provenance, "$", preserve_refs)

    async def _capture(self, value, provenance, path, preserve_refs):
        if preserve_refs and isinstance(value, dict) and "$value_ref" in value:
            await self.resolve(value, path=path)
            return dict(value)
        return await self.store.put(value, provenance)

    async def _project(self, value, provenance, path, preserve_refs):
        if preserve_refs and isinstance(value, dict) and "$value_ref" in value:
            return await self._capture(value, provenance, path, preserve_refs)
        if isinstance(value, dict):
            projected = {}
            for key, item in value.items():
                field_path = f"{path}.{key}"
                if key in self.item_fields and isinstance(item, list):
                    projected[key] = [
                        await self._capture(
                            element,
                            {
                                **(provenance or {}),
                                "field": key,
                                "path": f"{field_path}[{index}]",
                            },
                            f"{field_path}[{index}]",
                            preserve_refs,
                        )
                        for index, element in enumerate(item)
                    ]
                elif key in self.fields:
                    projected[key] = await self._capture(
                        item,
                        {**(provenance or {}), "field": key, "path": field_path},
                        field_path,
                        preserve_refs,
                    )
                else:
                    projected[key] = await self._project(
                        item, provenance, field_path, preserve_refs
                    )
            return projected
        if isinstance(value, list):
            return [
                await self._project(item, provenance, f"{path}[{index}]", preserve_refs)
                for index, item in enumerate(value)
            ]
        return value

    async def resolve(self, value: Any, *, path: str = "$") -> Any:
        if isinstance(value, dict):
            if "$value_ref" in value:
                if set(value) != {"$value_ref"}:
                    raise ValueReferenceError("invalid_reference", path)
                return await self.store.get(value["$value_ref"], path=path)
            return {
                key: await self.resolve(item, path=f"{path}.{key}")
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                await self.resolve(item, path=f"{path}[{index}]")
                for index, item in enumerate(value)
            ]
        return value

    async def known_ids(
        self, path: str, *, task_id: str | None, limit: int = 20
    ) -> list[str]:
        """Live ids captured under the last field name of `path` anywhere in
        the run, else every live id of the task."""
        fields = _field_names(path)
        if fields:
            ids = await self.store.live_ids({"field": {"$in": fields}}, limit)
            if ids:
                return ids
        if not task_id:
            return []
        return await self.store.live_ids({"task_id": task_id}, limit)
