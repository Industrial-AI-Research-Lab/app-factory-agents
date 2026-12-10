import logging
from copy import deepcopy

from research.collection_followup import QUERY_OPERATION
from research.exact_tool_runtime import ExactToolRuntime
from research.exact_value_context import materialize_reference_text
from research.output_rejection import output_rejection_message, output_repairable
from research.reference_schema import REFERENCE_INSTRUCTIONS
from research.tool_envelope import bounded_query_body, result_body
from storage.tool_value_store import ValueReferenceError

logger = logging.getLogger(__name__)


class AgentToolRuntime(ExactToolRuntime):
    instructions = REFERENCE_INSTRUCTIONS

    async def materialize_text(self, content):
        return await materialize_reference_text(self.store, content)

    def repairable(self, error):
        return output_repairable(error)

    async def rejection_message(self, error):
        return await output_rejection_message(self, error)

    async def followup_card_result(self, name, result):
        """(keep, value): the chat card keeps a query result only once its
        references resolve; other tool results pass through unchanged."""
        if self.operations.get(name) != QUERY_OPERATION:
            return True, result
        bounded = deepcopy(result)
        body = result_body(bounded)
        if body is not None and isinstance(body.get("rows"), list):
            body.update(bounded_query_body(body))
        try:
            return True, await self.references.resolve(bounded)
        except ValueReferenceError:
            logger.warning(
                "[POSTRUN_CHAT] agent=%s tool=%s — query result not resolvable "
                "for the card, skipped",
                self.agent.agent_id,
                name,
            )
            return False, None
