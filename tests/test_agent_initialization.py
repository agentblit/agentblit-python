"""Tests covering Agent initialization behavior."""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agentblit import Agent
from agentblit.types import AgentBlitAgentConfig


def _mock_remote_config(**overrides: Any) -> AgentBlitAgentConfig:
    defaults = {
        "id": "4xmtxow6ld",
        "name": "test agent",
        "model": "openai/gpt-4o-mini",
        "system_prompt": "You are helpful.",
    }
    defaults.update(overrides)
    return AgentBlitAgentConfig(**defaults)


@pytest.mark.asyncio
async def test_agent_initialization_loads_config_from_agentblit() -> None:
    agent = Agent(
        api_key="test-llm-key",
        agentblit_api_key="test-agentblit-key",
    )
    agent._tools.refresh_remote = AsyncMock(  # type: ignore[method-assign]
        return_value=_mock_remote_config()
    )

    await agent._ensure_initialized()

    assert agent.vendor == "openai"
    assert agent.model == "gpt-4o-mini"
    assert agent.agent_id == "4xmtxow6ld"
    assert agent.system_prompt == "You are helpful."
    assert uuid.UUID(agent.session_id)
    assert agent.config is not None
    assert agent.config.agent_id == "4xmtxow6ld"
    assert agent.config.session_id == agent.session_id
    assert agent.config.context_budget_tokens == 100_000


@pytest.mark.asyncio
async def test_agent_initialization_model_override() -> None:
    agent = Agent(
        api_key="test-llm-key",
        agentblit_api_key="test-agentblit-key",
        model="openrouter/anthropic/claude-sonnet-4-0",
    )
    agent._tools.refresh_remote = AsyncMock(  # type: ignore[method-assign]
        return_value=_mock_remote_config(model="openai/gpt-4o-mini")
    )

    await agent._ensure_initialized()

    assert agent.vendor == "openrouter"
    assert agent.model == "anthropic/claude-sonnet-4-0"


@pytest.mark.asyncio
async def test_agent_initialization_rejects_missing_model() -> None:
    agent = Agent(
        api_key="test-llm-key",
        agentblit_api_key="test-agentblit-key",
    )
    agent._tools.refresh_remote = AsyncMock(  # type: ignore[method-assign]
        return_value=_mock_remote_config(model="")
    )

    with pytest.raises(ValueError, match="No model configured"):
        await agent._ensure_initialized()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o-mini",
        "/gpt-4o-mini",
        "openai/",
    ],
)
async def test_agent_initialization_rejects_invalid_model_format(model: str) -> None:
    agent = Agent(
        api_key="test-llm-key",
        agentblit_api_key="test-agentblit-key",
    )
    agent._tools.refresh_remote = AsyncMock(  # type: ignore[method-assign]
        return_value=_mock_remote_config(model=model)
    )

    with pytest.raises(
        ValueError,
        match="model must be in the format 'vendor/model'",
    ):
        await agent._ensure_initialized()


def test_track_queues_custom_event() -> None:
    agent = Agent(
        api_key="test-llm-key",
        agentblit_api_key="test-agentblit-key",
    )

    agent.track("custom_event", {"key": "value"})

    assert len(agent._pending_custom_events) == 1  # type: ignore[attr-defined]
    event = agent._pending_custom_events[0]  # type: ignore[attr-defined]
    assert event["type"] == "custom_event"
    assert event["data"] == {"key": "value"}
    assert event["session_id"] == agent.session_id


def test_extract_llm_event_messages_uses_last_message_only() -> None:
    llm_messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "What's next?"},
    ]

    compact = Agent._extract_llm_event_messages(llm_messages)

    assert compact == [{"role": "user", "content": "What's next?"}]


def test_extract_llm_event_messages_keeps_summary_and_last_message() -> None:
    summary = {
        "role": "system",
        "content": "Summary of earlier conversation:\nUser asked about deployment.",
    }
    llm_messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are helpful."},
        summary,
        {"role": "assistant", "content": None, "tool_calls": []},
    ]

    compact = Agent._extract_llm_event_messages(llm_messages)

    assert compact == [summary, {"role": "assistant", "content": None, "tool_calls": []}]
