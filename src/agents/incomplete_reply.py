"""A tool call lost between the model host and AppFactory leaves one trace: the
output-token bill. Healthy replies carry at least as many visible characters as
billed answer tokens, so a clear shortfall means part of the reply was lost."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional

MIN_BILLED_TOKENS = 20
MIN_SHORTFALL_TOKENS = 30

_LATIN = re.compile("[A-Za-z]")
_CYRILLIC = re.compile("[\u0400-\u04ff]")
_CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")
_CJK_DOMINANT_SHARE = 0.3


@dataclass(frozen=True)
class IncompleteReply:
    kind: Literal["blank", "short"]
    billed_tokens: int
    received_chars: int


def detect_incomplete_reply(
    *,
    text: str,
    has_tool_calls: bool,
    stop_reason: Optional[str],
    usage: Optional[Mapping[str, Any]],
    reasoning: Optional[Mapping[str, int]],
) -> Optional[IncompleteReply]:
    if reasoning is None or has_tool_calls or stop_reason != "stop":
        return None
    completion_tokens = int((usage or {}).get("completion_tokens") or 0)
    billed = completion_tokens - int(reasoning.get("reasoning_tokens") or 0)
    if billed < MIN_BILLED_TOKENS:
        return None
    received = len(text or "")
    if not (text or "").strip():
        return IncompleteReply(
            kind="blank", billed_tokens=billed, received_chars=received
        )
    if not _bill_is_readable(text, reasoning):
        return None
    if billed - received >= MIN_SHORTFALL_TOKENS:
        return IncompleteReply(
            kind="short", billed_tokens=billed, received_chars=received
        )
    return None


def _bill_is_readable(text: str, reasoning: Mapping[str, int]) -> bool:
    # OpenAI reasoning models hide their thinking behind an encrypted block and
    # under-report reasoning_tokens, so even a healthy "OK" bills ~60 answer tokens.
    if reasoning.get("encrypted_items"):
        return False
    # Some hosts bill reasoning tokens yet send no reasoning text, so the count
    # cannot be checked against anything that arrived.
    if reasoning.get("reasoning_tokens") and not reasoning.get("text_chars"):
        return False
    # The reverse: reasoning arrived but was reported as 0 tokens, so the
    # thinking is counted as answer.
    if not reasoning.get("reasoning_tokens") and (
        reasoning.get("text_chars") or reasoning.get("detail_items")
    ):
        return False
    return not _is_mostly_cjk(text)


def _is_mostly_cjk(text: str) -> bool:
    # One CJK character can cost more than one token, so a healthy reply in
    # these scripts can have fewer characters than billed tokens.
    cjk = len(_CJK.findall(text))
    letters = len(_LATIN.findall(text)) + len(_CYRILLIC.findall(text)) + cjk
    return letters > 0 and cjk / letters > _CJK_DOMINANT_SHARE
