"""Tests for memory compaction and tool round repair."""

from __future__ import annotations

from typing import Any

import pytest

from agentblit import ChatMemory
from agentblit.memory import SUMMARY_PREFIX, _estimate_tokens


def assistant_calls(*ids: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "tool", "arguments": "{}"}}
            for call_id in ids
        ],
    }


def tool_result(call_id: str, content: str = "ok") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


@pytest.mark.asyncio
async def test_compaction_persists_and_folds_the_prior_summary() -> None:
    summarized = []

    async def summarize(messages: list[dict[str, Any]]) -> str:
        summarized.append(messages)
        return f"summary {len(summarized)}"

    memory = ChatMemory(1000, summarize)
    old = {"role": "user", "content": "é" * 4300}
    recent = {"role": "user", "content": "recent " * 200}
    memory.extend([old, recent])

    built = await memory.build_messages_for_llm("system")
    first_summary = {"role": "system", "content": SUMMARY_PREFIX + "summary 1"}
    assert memory.messages == [first_summary, recent]
    assert built == [{"role": "system", "content": "system"}, *memory.messages]
    assert await memory.build_messages_for_llm("system") == built
    assert summarized == [[old]]

    newest = {"role": "assistant", "content": "z" * 2800}
    memory.append(newest)
    await memory.build_messages_for_llm("system")
    assert summarized == [[old], [first_summary, recent]]
    assert memory.messages == [
        {"role": "system", "content": SUMMARY_PREFIX + "summary 2"}, newest,
    ]


def test_token_estimate_uses_compact_unicode_json() -> None:
    assert _estimate_tokens([{"content": "éééé"}]) == (len('[{"content":"éééé"}]') + 3) // 4
    assert ChatMemory().context_budget_tokens == 100_000
    with pytest.raises(ValueError, match="context_budget_tokens must be at least 1000"):
        ChatMemory(999)


@pytest.mark.asyncio
async def test_cut_before_trailing_tool_results_keeps_entire_round() -> None:
    summarized = []

    async def summarize(messages: list[dict[str, Any]]) -> str:
        summarized.extend(messages)
        return "older"

    memory = ChatMemory(1000, summarize)
    old = {"role": "user", "content": "run tools " * 500}
    round_messages = [assistant_calls("a", "b"), tool_result("a"), tool_result("b", "x" * 1300)]
    memory.extend([old, *round_messages])
    await memory.build_messages_for_llm("system")

    assert summarized == [old]
    assert memory.messages[1:] == round_messages


@pytest.mark.asyncio
async def test_older_tool_pair_moves_into_summary_together_and_output_shrinks() -> None:
    summarized = []

    async def summarize(messages: list[dict[str, Any]]) -> str:
        summarized.extend(messages)
        return "older"

    memory = ChatMemory(1000, summarize)
    assistant = assistant_calls("a")
    result = tool_result("a", "x" * 4500)
    recent = {"role": "user", "content": "okay"}
    memory.extend([assistant, result, recent])
    await memory.build_messages_for_llm("system")

    assert summarized == [assistant, tool_result("a", "[tool output omitted, 4500 chars]")]
    assert memory.messages[1:] == [recent]
    assert result["content"] == "x" * 4500


@pytest.mark.asyncio
async def test_replace_keeps_trailing_partial_round_and_drops_stale_rounds() -> None:
    memory = ChatMemory(1000)
    user = {"role": "user", "content": "latest " * 600}
    current = [assistant_calls("done", "pending"), tool_result("done", "x" * 4500)]
    memory.replace([
        assistant_calls("old_done", "old_pending"), tool_result("old_done"), user,
        tool_result("old_pending"), tool_result("orphan"), *current,
    ])
    assert memory.messages == [user, *current]
    await memory.build_messages_for_llm("system")
    assert memory.messages[1:] == current


def test_drop_screenshot_follow_ups_keeps_user_image_uploads() -> None:
    memory = ChatMemory()
    image = {"type": "image_url", "image_url": {"url": "https://example.test/image"}}
    screenshot = {
        "role": "user",
        "content": [{"type": "text", "text": "Screenshot 1920x1080"}, image],
    }
    upload = {"role": "user", "content": [{"type": "text", "text": "My photo"}, image]}
    memory.extend([upload, screenshot])
    memory.drop_screenshot_follow_ups()
    assert memory.messages == [upload]
