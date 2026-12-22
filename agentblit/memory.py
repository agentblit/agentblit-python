"""Conversation memory with token-budgeted, in-place compaction."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from agentblit.types import SummarizeFn

SUMMARY_PREFIX = "Summary of earlier conversation:\n"
DEFAULT_CONTEXT_BUDGET_TOKENS = 100_000
TOOL_OUTPUT_MAX_CHARS = 2_000
KEEP_RATIO = 0.3


class ChatMemory:
    """Keep recent conversation verbatim and compact older history in place."""

    def __init__(
        self,
        context_budget_tokens: int = DEFAULT_CONTEXT_BUDGET_TOKENS,
        summarize_fn: SummarizeFn | None = None,
    ) -> None:
        if context_budget_tokens < 1_000:
            raise ValueError("context_budget_tokens must be at least 1000")
        self.context_budget_tokens = context_budget_tokens
        self._summarize_fn = summarize_fn
        self._messages: list[dict[str, Any]] = []

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Stored messages, including any persisted summary."""
        return list(self._messages)

    def append(self, message: dict[str, Any]) -> None:
        self._messages.append(message)

    def extend(self, messages: Sequence[dict[str, Any]]) -> None:
        self._messages.extend(messages)

    def replace(self, messages: Sequence[dict[str, Any]]) -> None:
        """Restore a thread, preserving any pending tool round at its end."""
        self._messages[:] = repair_tool_pairing(messages)

    def clear(self) -> None:
        self._messages.clear()

    def drop_screenshot_follow_ups(self) -> None:
        """Remove older computer screenshot follow-ups."""
        for index in range(len(self._messages) - 1, -1, -1):
            message = self._messages[index]
            content = message.get("content")
            if message.get("role") != "user" or not isinstance(content, list):
                continue
            text = next(
                (part.get("text") for part in content if part.get("type") == "text"),
                None,
            )
            if (
                isinstance(text, str)
                and re.search(r"Screenshot \d+x\d+", text)
                and any(part.get("type") == "image_url" for part in content)
            ):
                del self._messages[index]

    async def build_messages_for_llm(self, system_prompt: str) -> list[dict[str, Any]]:
        """Return the system prompt plus stored memory, compacting if needed."""
        await self._compact_if_needed()
        return [{"role": "system", "content": system_prompt}, *self._messages]

    async def _compact_if_needed(self) -> None:
        self.replace(self._messages)
        messages = self.messages
        if _estimate_tokens(messages) <= self.context_budget_tokens:
            return

        keep_tokens = max(1, int(self.context_budget_tokens * KEEP_RATIO))
        used = 0
        keep_start = 0
        for index in range(len(messages) - 1, -1, -1):
            used += _estimate_tokens([messages[index]])
            if used >= keep_tokens:
                keep_start = index
                break

        keep_start = snap_to_safe_cut(messages, keep_start)
        if keep_start == 0 and len(messages) > 1:
            keep_start = snap_to_safe_cut(messages, len(messages) - 1)
        if keep_start == 0:
            if not _pending_tool_round(messages):
                self.replace(_shrink_tool_outputs(messages))
            return

        older = messages[:keep_start]
        recent = messages[keep_start:]
        first = older[0]
        prior_summary = first.get("content")
        has_prior = (
            first.get("role") == "system"
            and isinstance(prior_summary, str)
            and prior_summary.startswith(SUMMARY_PREFIX)
        )
        to_summarize = _shrink_tool_outputs(older[1:] if has_prior else older)
        if self._summarize_fn is None:
            summary_text = f"[Earlier conversation truncated: {len(to_summarize)} message(s).]"
        else:
            if has_prior and prior_summary != SUMMARY_PREFIX:
                to_summarize.insert(0, first)
            summary_text = await self._summarize_fn(to_summarize)

        if self._messages != messages:
            return
        self.replace([
            {"role": "system", "content": SUMMARY_PREFIX + summary_text},
            *recent,
        ])


def _estimate_tokens(messages: Sequence[dict[str, Any]]) -> int:
    try:
        encoded = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        return (len(encoded) + 3) // 4
    except (TypeError, ValueError):
        return len(messages) * 500


def _tool_call_ids(message: dict[str, Any]) -> set[str]:
    if message.get("role") != "assistant" or not isinstance(message.get("tool_calls"), list):
        return set()
    return {
        call["id"] for call in message["tool_calls"]
        if isinstance(call.get("id"), str) and call["id"]
    }


def _pending_tool_round(messages: Sequence[dict[str, Any]]) -> bool:
    answered = set()
    for message in reversed(messages):
        if message.get("role") == "tool":
            answered.add(message.get("tool_call_id"))
        else:
            return bool(_tool_call_ids(message) - answered)
    return False


def snap_to_safe_cut(messages: Sequence[dict[str, Any]], start: int) -> int:
    """Move a compaction boundary so it cannot split a tool round."""
    start = max(0, min(start, len(messages)))
    cut = start
    while cut < len(messages) and messages[cut].get("role") == "tool":
        cut += 1
    # Preserve a final tool round, including any results already recorded on interrupt.
    if cut == len(messages) and cut > start:
        cut = start
        while cut > 0 and messages[cut].get("role") == "tool":
            cut -= 1
    while cut > 0 and _tool_call_ids(messages[cut - 1]):
        cut -= 1
    return cut


def _shrink_tool_outputs(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    shrunk = []
    for message in messages:
        content = message.get("content")
        if (
            message.get("role") == "tool"
            and isinstance(content, str)
            and len(content) > TOOL_OUTPUT_MAX_CHARS
        ):
            message = {**message, "content": f"[tool output omitted, {len(content)} chars]"}
        shrunk.append(message)
    return shrunk


def repair_tool_pairing(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep contiguous tool rounds and a trailing partial round for resume."""
    repaired: list[dict[str, Any]] = []
    round_messages: list[dict[str, Any]] = []
    missing: set[str] = set()

    for message in messages:
        if message.get("role") == "tool":
            tool_call_id = message.get("tool_call_id")
            if isinstance(tool_call_id, str) and tool_call_id in missing:
                round_messages.append(message)
                missing.remove(tool_call_id)
            continue
        if not missing:
            repaired.extend(round_messages)
        missing = _tool_call_ids(message)
        if missing:
            round_messages = [message]
        else:
            round_messages = []
            repaired.append(message)

    repaired.extend(round_messages)
    return repaired
