"""Tests for end-user access tokens on remote tool calls."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from agentblit import GetAccessToken
from agentblit.tools import ToolRegistry
from agentblit.types import ToolDefinition


def _registry(
    monkeypatch: pytest.MonkeyPatch,
    get_access_token: GetAccessToken | None,
    results: list[dict[str, Any]] | None = None,
) -> tuple[ToolRegistry, list[httpx.Request]]:
    requests: list[httpx.Request] = []
    pending = list(results or [{"result": "ok"}])

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"results": [{"tool_call_id": "c1", **pending.pop(0)}]})

    registry = ToolRegistry(
        base_url="https://agentblit.test", api_key="ab-key", get_access_token=get_access_token
    )
    registry._remote["go"] = ToolDefinition(
        name="go", description="", input_schema={}, permission_mode="always_allow"
    )
    monkeypatch.setattr(
        registry, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle))
    )
    return registry, requests


@pytest.mark.asyncio
async def test_fresh_token_for_every_request_and_elicitation_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = 0

    async def token() -> str:
        nonlocal count
        count += 1
        return f"token-{count}"

    registry, requests = _registry(
        monkeypatch,
        token,
        [{"elicitation_required": {"message": "City?"}}, {"result": "ok"}, {"result": "ok"}],
    )
    await registry.execute("c1", "go", "{}")
    await registry.execute("c1", "go", "{}")

    assert [r.headers["authorization"] for r in requests] == [
        "Bearer token-1", "Bearer token-2", "Bearer token-3",
    ]
    assert all(r.headers["x-api-key"] == "ab-key" for r in requests)
    assert all(b"token-" not in r.content for r in requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", [None, lambda: None, lambda: "", lambda: "  "])
async def test_no_token_sends_no_authorization_header(
    monkeypatch: pytest.MonkeyPatch, callback: GetAccessToken | None
) -> None:
    registry, requests = _registry(monkeypatch, callback)
    assert await registry.execute("c1", "go", "{}") == '"ok"'
    assert "authorization" not in requests[0].headers


@pytest.mark.asyncio
async def test_sync_callback_is_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    registry, requests = _registry(monkeypatch, lambda: " abc ")
    await registry.execute("c1", "go", "{}")
    assert requests[0].headers["authorization"] == "Bearer abc"


def _raise() -> str:
    raise RuntimeError("SECRET")


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", [_raise, lambda: "SECRET\nx", lambda: "SECRET\u20ac", lambda: 5])
async def test_bad_token_is_not_sent_and_does_not_leak(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, callback: Any
) -> None:
    registry, requests = _registry(monkeypatch, callback)
    result = await registry.execute("c1", "go", "{}")
    assert "access token" in result
    assert "SECRET" not in result
    assert "SECRET" not in caplog.text
    assert requests == []
