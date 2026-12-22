"""Tests for tool execution, elicitation, and run_sync."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agentblit import Agent, tool
from agentblit.tools import ToolRegistry
from agentblit.types import ToolDefinition


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)
        self.reason_phrase = "Bad Request" if status_code >= 400 else "OK"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://console.agentblit.com")
            raise httpx.HTTPStatusError(
                "error",
                request=request,
                response=httpx.Response(self.status_code, request=request),
            )

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeClient:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self.responses = responses
        self.posts: list[dict[str, Any]] = []

    async def __aenter__(self) -> "_FakeClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def post(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
    ) -> _FakeResponse:
        self.posts.append({"url": url, "json": json or {}})
        if not self.responses:
            raise AssertionError("unexpected extra POST")
        return self.responses.pop(0)


def _registry() -> ToolRegistry:
    return ToolRegistry(
        base_url="https://console.agentblit.com",
        api_key="test-key",
        session_id="sess-1",
    )


def test_tool_decorator_uses_explicit_input_schema() -> None:
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }

    @tool(name="lookup", description="Look up a city.", input_schema=schema)
    def lookup(payload: dict[str, Any]) -> str:
        return str(payload["city"])

    registry = _registry()
    registry.register(lookup)
    tools = registry.to_openai_tools()
    assert tools[0]["function"]["parameters"] == schema


@pytest.mark.asyncio
async def test_execute_batch_retries_elicitation_until_accept() -> None:
    registry = _registry()
    registry._remote["weather"] = ToolDefinition(
        name="weather",
        description="Weather",
        input_schema={"type": "object", "properties": {}},
    )
    client = _FakeClient(
        [
            _FakeResponse(
                {
                    "results": [
                        {
                            "tool_call_id": "call_1",
                            "elicitation_required": {
                                "message": "Which city?",
                                "requestedSchema": {
                                    "type": "object",
                                    "properties": {
                                        "city": {"type": "string", "title": "City"}
                                    },
                                    "required": ["city"],
                                },
                            },
                        }
                    ]
                }
            ),
            _FakeResponse(
                {
                    "results": [
                        {
                            "tool_call_id": "call_1",
                            "result": {"content": [{"type": "text", "text": "sunny"}]},
                        }
                    ]
                }
            ),
        ]
    )
    registry._http_client = lambda: client  # type: ignore[method-assign]

    seen: list[str] = []

    async def elicitation_callback(tool_name: str, request: dict[str, Any]) -> dict[str, Any]:
        seen.append(tool_name)
        assert request["message"] == "Which city?"
        return {"action": "accept", "content": {"city": "Berlin"}}

    results = await registry.execute_batch(
        [
            {
                "id": "call_1",
                "function": {"name": "weather", "arguments": "{}"},
            }
        ],
        elicitation_callback=elicitation_callback,
    )

    assert seen == ["weather"]
    assert json.loads(results["call_1"])["content"][0]["text"] == "sunny"
    assert client.posts[0]["json"]["session_id"] == "sess-1"
    assert "elicitation_result" not in client.posts[0]["json"]
    assert client.posts[1]["json"]["elicitation_result"] == {
        "action": "accept",
        "content": {"city": "Berlin"},
    }


@pytest.mark.asyncio
async def test_execute_batch_cancels_elicitation_when_callback_missing() -> None:
    registry = _registry()
    registry._remote["weather"] = ToolDefinition(
        name="weather",
        description="Weather",
        input_schema={"type": "object", "properties": {}},
    )
    client = _FakeClient(
        [
            _FakeResponse(
                {
                    "results": [
                        {
                            "tool_call_id": "call_1",
                            "elicitation_required": {"message": "Which city?"},
                        }
                    ]
                }
            ),
            _FakeResponse(
                {
                    "results": [
                        {
                            "tool_call_id": "call_1",
                            "error": "elicitation cancelled",
                        }
                    ]
                }
            ),
        ]
    )
    registry._http_client = lambda: client  # type: ignore[method-assign]

    results = await registry.execute_batch(
        [{"id": "call_1", "function": {"name": "weather", "arguments": "{}"}}]
    )

    assert json.loads(results["call_1"]) == {"error": "elicitation cancelled"}
    assert client.posts[1]["json"]["elicitation_result"] == {"action": "cancel"}


@pytest.mark.asyncio
async def test_remote_http_error_is_returned_not_raised() -> None:
    registry = _registry()
    registry._remote["weather"] = ToolDefinition(
        name="weather",
        description="Weather",
        input_schema={"type": "object", "properties": {}},
    )
    client = _FakeClient([_FakeResponse({}, status_code=500)])
    registry._http_client = lambda: client  # type: ignore[method-assign]

    result = await registry.execute("call_1", "weather", "{}")

    payload = json.loads(result)
    assert "AgentBlit request failed for POST" in payload["error"]
    assert "500" in payload["error"]


@pytest.mark.asyncio
async def test_run_sync_concatenates_stream() -> None:
    agent = Agent(api_key="llm", agentblit_api_key="agentblit")

    async def fake_run(user_input: str):
        assert user_input == "hi"
        yield "hel"
        yield "lo"

    agent.run = fake_run  # type: ignore[method-assign]
    assert await agent.run_sync("hi") == "hello"


def test_session_id_override_is_forwarded() -> None:
    agent = Agent(
        api_key="llm",
        agentblit_api_key="agentblit",
        session_id="user-42",
    )
    assert agent.session_id == "user-42"
    assert agent._tools.session_id == "user-42"
