import json
import logging
from copy import deepcopy

from jsonschema import validators

from research.exact_attachment_io import signed_urls
from research.exact_tool_operations import (
    CAPTURE_FAILED,
    WRITE_OPERATIONS,
    operation_name,
    schema_mismatch,
)
from research.exact_tool_rejection import rejected_call
from research.exact_tool_reuse import replay_saved_call, saved_call
from research.exact_value_context import project_context_values
from research.report_bindings import report_data_source
from research.tool_bindings import bind_research_arguments
from research.reference_arguments import (
    agent_selected_arguments,
    check_artifact_pairs,
    check_output_references,
    ITEM_REFERENCE_FIELDS,
    check_reference_origins,
    pin_source_artifacts,
)
from research.task_types import current_task_type
from schemas import TaskSchema
from storage.tool_value_store import ValueReferenceStore
from utils.schema_violation import json_path
from research.reference_schema import (
    OPAQUE_FIELDS,
    agent_reference_tools,
)
from tools.ask_human import latest_call_pair, records_for_run, records_for_task
from tools.call_scope import SCOPED_TOOLS, call_scope_args
from tools.tool_argument_decoding import decode_stringified_arguments
from tools.value_references import ValueReferenceError, ValueReferences

logger = logging.getLogger(__name__)


class ExactToolRuntime:
    def __init__(self, agent, tools):
        self.agent = agent
        context = agent.shared_context
        self.store = ValueReferenceStore(
            context.storage, context.tenant_id, context.project_id, context.run_id
        )
        self.task_id = TaskSchema.scope(agent.current_task)["task_id"]
        self.references = ValueReferences(
            self.store,
            fields=OPAQUE_FIELDS,
            item_fields=set(ITEM_REFERENCE_FIELDS),
        )
        self.wire_schemas = {
            tool["function"]["name"]: deepcopy(tool["function"].get("parameters", {}))
            for tool in tools
        }
        self.operations = {}
        registry = getattr(getattr(agent, "tool_registry", None), "tools", []) or []
        for name in self.wire_schemas:
            match = next((item for item in registry if item.get("name") == name), {})
            self.operations[name] = operation_name(name, match.get("rpc_name"))
        self.tools = agent_reference_tools(
            tools, self.operations, current_task_type(agent)
        )

    async def prepare(self, name, arguments, deferred=frozenset()):
        if name not in self.wire_schemas:
            raise ValueReferenceError("VALUE_REFERENCE_TOOL_DENIED", "$.tool")
        if not isinstance(arguments, dict):
            raise ValueReferenceError("RESOLVED_ARGUMENT_INVALID", "$")
        operation = self.operations[name]
        report_bound = report_data_source(self.agent, operation)
        arguments = decode_stringified_arguments(
            self.wire_schemas[name], arguments, name
        )
        selected = agent_selected_arguments(
            operation, arguments, bool(report_bound), current_task_type(self.agent)
        )
        await check_reference_origins(self, selected)
        resolved = await signed_urls(
            self, selected, await self.references.resolve(selected)
        )
        resolved = await bind_research_arguments(
            self.agent, operation, resolved, runtime=self
        )
        if report_bound:
            await pin_source_artifacts(self, selected, resolved)
        await check_artifact_pairs(self, selected, resolved)
        self._validate(name, resolved, deferred)
        return resolved

    def _validate(self, name, resolved, deferred=frozenset()):
        schema = self.wire_schemas[name]
        if deferred:
            required = [
                key for key in schema.get("required", []) if key not in deferred
            ]
            schema = {**schema, "required": required}
        validator = validators.validator_for(schema)(schema)
        error = next(validator.iter_errors(resolved), None)
        if error:
            raise ValueReferenceError(
                "RESOLVED_ARGUMENT_INVALID",
                json_path(error.absolute_path),
                schema_mismatch(error),
            )

    async def _add_deferred(self, name, given, args, obtain):
        added = await obtain()
        await check_reference_origins(self, added)
        args = {**args, **await self.references.resolve(added)}
        self._validate(name, args)
        return {**given, **added}, args

    async def _ensure_call(self, payload, given):
        """(id of this call's journal record, whether this runtime wrote it).

        The runner journals a call before dispatch; when this task's latest
        record for the id is still open by the shared pairing rule, that is
        the record and nothing is written."""
        context = self.agent.shared_context
        call_id = payload.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueReferenceError("VALUE_REFERENCE_CALL_REQUIRED", "$.tool_call_id")
        scope = TaskSchema.scope(self.agent.current_task)
        records = await context.message_store.get_tool_records_for_call(
            context.project_id, call_id
        )
        pair = latest_call_pair(
            records_for_task(records_for_run(records, context.run_id), scope["task_id"])
        )
        if pair is not None and pair.get("result") is None:
            return pair["call"].get("id"), False
        written = await context.message_store.append_tool_call(
            context.project_id,
            call_id,
            payload["tool"],
            json.dumps(given),
            run_id=context.run_id,
            agent_id=self.agent.agent_id,
            **scope,
        )
        return (written or {}).get("id"), True

    def _given_arguments(self, name, payload):
        given = payload.get("args", {})
        if name in self.wire_schemas and isinstance(given, dict):
            return decode_stringified_arguments(self.wire_schemas[name], given, name)
        return given

    async def execute(self, payload, deferred=None):
        """`deferred` is (fields, obtain): arguments that cost something to
        create, obtained only after binding succeeded and no saved call is reused."""
        name = payload.get("tool")
        dispatched = dispatched_write = False
        fields, obtain = deferred or (frozenset(), None)
        try:
            given = self._given_arguments(name, payload)
            args = await self.prepare(name, given, fields)
            operation = self.operations[name]
            input_digest, previous = await saved_call(self, operation, given, args)
            if previous is None and obtain is not None:
                given, args = await self._add_deferred(name, given, args, obtain)
            journal_id, own_journal = await self._ensure_call(payload, given)
            self.agent.ensure_not_cancelled("exact_tool_dispatch")
            call_id = payload["tool_call_id"]
            if previous is not None:
                result = await replay_saved_call(
                    self, name, call_id, previous, input_digest, journal_id
                )
            else:
                if name in SCOPED_TOOLS:
                    args = {**args, **call_scope_args(self.agent, call_id)}
                dispatched = True
                dispatched_write = operation in WRITE_OPERATIONS

                async def project_result(result):
                    try:
                        return await self.capture(
                            name, given, result, call_id, input_digest,
                            anchor_message_id=journal_id,
                        )
                    except ValueReferenceError:
                        raise
                    except Exception as error:
                        # The call went out; an escaping error would read as
                        # "never ran" and invite a repeat of a paid or write call.
                        logger.exception(
                            "[VALUE_REF] project_id=%s tool=%s tool_call_id=%s"
                            " — result capture failed",
                            self.store.scope["project_id"],
                            name,
                            call_id,
                        )
                        raise ValueReferenceError(CAPTURE_FAILED, "$.output") from error

                result = await self.agent.execute_tool(
                    name, args, public_params=given, result_transform=project_result
                )
            if own_journal:
                context = self.agent.shared_context
                await context.message_store.append_tool_result(
                    context.project_id,
                    call_id,
                    name,
                    result,
                    "error" if result.get("status") == "error" else "ok",
                    run_id=context.run_id,
                    agent_id=self.agent.agent_id,
                    task_id=self.task_id,
                )
            return result
        except ValueReferenceError as error:
            return rejected_call(self, name, error, dispatched, dispatched_write)

    async def capture(
        self,
        name,
        args,
        result,
        call_id,
        input_digest=None,
        reused_from=None,
        anchor_message_id=None,
    ):
        value = deepcopy(result)
        if isinstance(value, dict) and isinstance(value.get("data"), (dict, list)):
            value.pop("text", None)
            value.pop("content", None)
        provenance = {
            "tool_call_id": call_id,
            "operation": self.operations[name],
            "input_digest": input_digest,
        }
        if anchor_message_id:
            provenance["anchor_message_id"] = anchor_message_id
        if reused_from is not None:
            provenance.update(reused=True, reused_from=reused_from)
        if name in {"attachment_presign_get", "attachment_presign_put"}:
            provenance["method"] = "GET" if name == "attachment_presign_get" else "PUT"
            provenance["attachment_id"] = value.get("attachment_id", value.get("id"))
            provenance["filename"] = value.get("filename")
            if "id" in value:
                value["id"] = await self.store.put(
                    value["id"], {**provenance, "field": "attachment_id"}
                )
            return await self.references.project(value, provenance=provenance)
        if name == "attachment_list":
            return await project_context_values(self, value, provenance)
        from research.value_capture import capture_research_value

        return await capture_research_value(
            self, self.operations[name], args, value, provenance
        )

    async def project_context(self, value):
        context = self.agent.shared_context
        anchor = await context.storage.db.messages.find_one(
            {"project_id": context.project_id, "run_id": context.run_id},
            sort=[("sequence", -1)],
        )
        if not anchor:
            raise ValueReferenceError("VALUE_REFERENCE_ORIGIN_MISSING", "$.context")
        return await project_context_values(
            self, value, {"anchor_message_id": anchor["id"], "operation": "context"}
        )

    async def resolve_output(self, output):
        from research.output_bindings import (
            bind_research_output,
            drop_bound_output,
        )

        output = drop_bound_output(self, output)
        await check_output_references(self, output)
        resolved = await self.references.resolve(output)
        return await bind_research_output(self, resolved)
