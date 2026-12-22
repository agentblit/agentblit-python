"""Exercise interrupted tool rounds with fake streaming and HTTP clients."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import pytest

from agentblit import (
    Agent,
    AgentInterruptedError,
    ApprovalDecision,
    ElicitationDecision,
    ToolRegistry,
    tool,
)
from agentblit.types import ApprovalMeta, ElicitationMeta, ElicitationRequest, ElicitationResult
from agentblit.utils import redact_chat_message_for_log, redact_tool_result_for_log


def tool_delta(index: int, name: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(
        index=index,
        id=f"call-{index}",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


class FakeLLM:
    def __init__(self, *rounds: str | list[SimpleNamespace]) -> None:
        self.rounds = list(rounds)
        self.requests: list[dict[str, Any]] = []
        self.closed_streams = 0
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **request: Any) -> Any:
        # Keep a snapshot so later tool handling cannot affect assertions.
        self.requests.append(json.loads(json.dumps(request)))
        if not request.get("stream"):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="summary"))])
        response = self.rounds.pop(0)

        async def stream():
            try:
                is_text = isinstance(response, str)
                yield SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop" if is_text else "tool_calls",
                    delta=SimpleNamespace(
                        content=response if is_text else None,
                        tool_calls=None if is_text else response,
                    ),
                )])
            finally:
                self.closed_streams += 1

        return stream()


class FakeHTTP:
    def __init__(self, remote_tools=(), respond=None) -> None:
        self.remote_tools = remote_tools
        self.respond = respond
        self.tool_posts: list[dict[str, Any]] = []
        self.event_batches: list[list[dict[str, Any]]] = []

    async def __aenter__(self) -> FakeHTTP:
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    async def get(self, url: str, **kwargs: Any) -> FakeResponse:
        assert url.endswith("/api/1.0/agent")
        return FakeResponse({
            "id": "test-agent",
            "model": "openai/test",
            "tools": [
                {
                    "type": "function",
                    "function": {"name": name},
                    "permission_mode": permission,
                }
                for name, permission in self.remote_tools
            ],
        })

    async def post(self, url: str, *, json: dict[str, Any], **kwargs: Any) -> FakeResponse:
        if url.endswith("/api/events/batch"):
            self.event_batches.append(json["events"])
            return FakeResponse({})
        assert url.endswith("/api/1.0/tools/call")
        self.tool_posts.append(json)
        call_id = json["tool_calls"][0]["id"]
        return FakeResponse({"results": [{"tool_call_id": call_id, **self.respond(call_id, json)}]})


class FakeResponse:
    status_code = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return self.payload


def make_agent(monkeypatch, llm, http=None, **options):
    http = http if http is not None else FakeHTTP()
    monkeypatch.setattr("agentblit.agent.AsyncOpenAI", lambda **kwargs: llm)
    monkeypatch.setattr("agentblit.agent.httpx.AsyncClient", lambda **kwargs: http)
    return Agent(api_key="llm", agentblit_api_key="agentblit", **options), http


async def collect(stream) -> str:
    return "".join([chunk async for chunk in stream])


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_approval_interrupt_and_resume(monkeypatch, approved: bool) -> None:
    invocations = []
    activities = []

    @tool(permission_mode="needs_approval")
    def save(value: int) -> int:
        invocations.append(value)
        return value

    async def unexpected_approval(*args):
        pytest.fail("interrupt mode should skip the host callback")

    llm = FakeLLM([tool_delta(0, "save", value=42)], "finished")
    agent, http = make_agent(
        monkeypatch, llm, interrupt_on_user_input=True, custom_tools=[save],
        on_tool_activity=activities.append, approval_callback=unexpected_approval,
    )
    with pytest.raises(AgentInterruptedError, match="Agent interrupted: approval required for save") as error:
        await agent.run_sync("Save.")
    interrupt, = error.value.interrupts
    assert json.loads(json.dumps(asdict(interrupt))) == {
        "id": "call-0", "kind": "approval", "tool_call_id": "call-0",
        "tool_name": "save", "args": {"value": 42}, "elicitation": None,
    }
    assert [call["id"] for call in agent.get_pending_tool_calls()] == ["call-0"]
    assert activities == invocations == []
    assert len(http.event_batches) == 1
    assert "agent_loop_error" not in {event["type"] for event in http.event_batches[0]}

    assert await collect(agent.resume([ApprovalDecision("call-0", approved)])) == "finished"
    assert invocations == ([42] if approved else [])
    assert activities[0].denied is (not approved)
    assert agent.get_pending_tool_calls() == []
    assert len(http.event_batches) == 2
    assert "agent_loop_error" not in {event["type"] for event in http.event_batches[1]}


@pytest.mark.asyncio
async def test_resume_with_no_pending_calls_errors(monkeypatch) -> None:
    agent, _ = make_agent(monkeypatch, FakeLLM())
    with pytest.raises(RuntimeError, match=r"resume\(\) requires .*pending tool_calls"):
        await collect(agent.resume([]))


@pytest.mark.asyncio
async def test_elicitation_interrupts_merge_and_completed_sibling_survives_restore(monkeypatch):
    def respond(call_id, payload):
        if call_id == "call-1":
            return {"result": {"value": 7}}
        if "elicitation_result" in payload:
            return {"result": payload["elicitation_result"]}
        return {"elicitation_required": {"message": f"Choose for {call_id}"}}

    http = FakeHTTP([("remote", "always_allow")], respond)
    llm = FakeLLM([tool_delta(idx, "remote", value=idx) for idx in range(3)], "done")
    agent, _ = make_agent(monkeypatch, llm, http, interrupt_on_user_input=True)
    with pytest.raises(AgentInterruptedError, match="2 user decisions required") as error:
        await agent.run_sync("Run batch.")
    assert [item.tool_call_id for item in error.value.interrupts] == ["call-0", "call-2"]
    assert json.loads(error.value.completed_tool_results["call-1"]) == {"value": 7}
    assert len(http.event_batches) == 1
    assert "agent_loop_error" not in {event["type"] for event in http.event_batches[0]}

    restored, _ = make_agent(monkeypatch, llm, http, interrupt_on_user_input=True)
    restored.memory.replace(json.loads(json.dumps(agent.memory.messages)))
    assert [call["id"] for call in restored.get_pending_tool_calls()] == ["call-0", "call-2"]
    assert await collect(restored.resume([
        ElicitationDecision("call-0", {"action": "accept", "content": {"choice": "A"}}),
        ElicitationDecision("call-2", {"action": "decline"}),
    ])) == "done"

    assert [p["tool_calls"][0]["id"] for p in http.tool_posts].count("call-1") == 1
    assert {m["tool_call_id"] for m in restored.memory.messages if m["role"] == "tool"} == {
        "call-0", "call-1", "call-2",
    }


@pytest.mark.asyncio
async def test_approval_then_elicitation_for_same_call(monkeypatch) -> None:
    def respond(call_id, payload):
        if "elicitation_result" in payload:
            return {"result": "resolved"}
        return {"elicitation_required": {"message": "Which one?"}}

    http = FakeHTTP([("remote", "needs_approval")], respond)
    llm = FakeLLM([tool_delta(0, "remote")], "done")
    agent, _ = make_agent(monkeypatch, llm, http, interrupt_on_user_input=True)
    with pytest.raises(AgentInterruptedError, match="approval required"):
        await agent.run_sync("Run.")
    with pytest.raises(AgentInterruptedError, match="elicitation required"):
        await collect(agent.resume([ApprovalDecision("call-0", True)]))
    assert await collect(agent.resume([ElicitationDecision("call-0", {"action": "accept"})])) == "done"


def test_close_dangling_tool_calls() -> None:
    agent = Agent("llm", agentblit_api_key="agentblit")
    earlier = {"id": "old", "function": {"name": "remote", "arguments": "{}"}}
    latest = {"id": "new", "function": {"name": "remote", "arguments": "{}"}}
    finished = {"id": "done", "function": {"name": "remote", "arguments": "{}"}}
    result = {"role": "tool", "tool_call_id": "done", "content": "original"}
    agent.memory.extend([
        {"role": "assistant", "tool_calls": [earlier]},
        {"role": "user", "content": "New prompt"},
        {"role": "assistant", "tool_calls": [finished, latest]},
        result,
    ])
    assert agent.close_dangling_tool_calls("Cancelled") == [earlier, latest]
    assert agent.close_dangling_tool_calls() == []
    assert agent.get_pending_tool_calls() == []
    tool_messages = {m["tool_call_id"]: m for m in agent.memory.messages if m["role"] == "tool"}
    assert tool_messages["done"] == result
    assert all(json.loads(tool_messages[id]["content"]) == {"error": "Cancelled"} for id in ["old", "new"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mocked", ["", "raw", {"mocked": True}, None])
@pytest.mark.parametrize("async_interceptor", [False, True])
async def test_tool_interceptor(mocked, async_interceptor):
    seen = []

    def intercept(call):
        seen.append(call)
        return mocked

    async def async_intercept(call):
        return intercept(call)

    registry = ToolRegistry("https://example.test", "key", interceptor=(
        async_intercept if async_interceptor else intercept
    ))

    @tool(permission_mode="needs_approval")
    def actual(value: int) -> int:
        return value + 1

    registry.register(actual)
    assert [i.tool_call_id for i in registry.collect_approval_interrupts([
        {"id": "id", "function": {"name": "actual", "arguments": "{}"}}
    ])] == ["id"]

    async def approve(name, args):
        return True

    # The mock can even resolve an unregistered tool.
    name = "actual" if mocked is None else "unregistered"
    result = await registry.execute("id", name, '{"value": 3}', approval_callback=approve)
    assert seen == [{"tool_call_id": "id", "tool_name": name, "args": {"value": 3}}]
    assert result == (mocked if isinstance(mocked, str) else json.dumps(4 if mocked is None else mocked))


@pytest.mark.asyncio
async def test_interceptor_runs_before_approval_interrupt(monkeypatch):
    @tool(permission_mode="needs_approval")
    def gated():
        pytest.fail("intercepted call should not execute")

    agent, _ = make_agent(
        monkeypatch, FakeLLM([tool_delta(0, "gated")], "done"),
        interrupt_on_user_input=True, custom_tools=[gated], tool_interceptor=lambda call: "",
    )
    assert await agent.run_sync("Use gated.") == "done"
    assert next(m for m in agent.memory.messages if m["role"] == "tool")["content"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("with_meta", [False, True])
async def test_legacy_and_metadata_callbacks(monkeypatch, with_meta: bool) -> None:
    seen = []

    async def approve(tool_name, args, /):
        seen.append((tool_name, args))
        return True

    async def approve_meta(tool_name, args, *meta):
        assert meta == ({"tool_call_id": "call-0"},)
        return await approve(tool_name, args)

    async def elicit(tool_name: str, request: ElicitationRequest) -> ElicitationResult:
        seen.append((tool_name, request))
        return {"action": "accept"}

    async def elicit_meta(tool_name: str, request: ElicitationRequest, meta: ElicitationMeta):
        assert meta == {"tool_call_id": "call-0", "args": {"value": 1}}
        return await elicit(tool_name, request)

    def respond(call_id, payload):
        if "elicitation_result" in payload:
            return {"result": "ok"}
        return {"elicitation_required": {"message": "Pick one"}}

    agent, _ = make_agent(
        monkeypatch, FakeLLM([tool_delta(0, "remote", value=1)], "done"),
        FakeHTTP([("remote", "needs_approval")], respond),
        approval_callback=approve_meta if with_meta else approve,
        elicitation_callback=elicit_meta if with_meta else elicit,
    )
    assert await agent.run_sync("Run.") == "done"
    assert seen == [("remote", {"value": 1}), ("remote", {"message": "Pick one"})]


@pytest.mark.asyncio
async def test_callback_type_error_is_not_retried(monkeypatch) -> None:
    seen = []

    async def approve(name: str, args: dict, meta: ApprovalMeta) -> bool:
        seen.append(meta)
        raise TypeError("raised by callback")

    agent, _ = make_agent(
        monkeypatch, FakeLLM([tool_delta(0, "remote")]),
        FakeHTTP([("remote", "needs_approval")]), approval_callback=approve,
    )
    with pytest.raises(TypeError, match="raised by callback"):
        await agent.run_sync("Run.")
    assert seen == [{"tool_call_id": "call-0"}]


@pytest.mark.asyncio
async def test_cancelled_remote_sibling_propagates(monkeypatch) -> None:
    registry = ToolRegistry("https://example.test", "key")

    def respond(call_id, payload):
        if call_id == "cancel":
            raise asyncio.CancelledError
        return {"elicitation_required": {"message": "Choose"}}

    monkeypatch.setattr(
        "agentblit.tools.httpx.AsyncClient", lambda **kwargs: FakeHTTP(respond=respond),
    )
    from agentblit.types import AgentInterrupt, ToolDefinition

    registry._remote["remote"] = ToolDefinition("remote", "", {})

    async def elicit(name, request, meta):
        call_id = meta["tool_call_id"]
        raise AgentInterruptedError([AgentInterrupt(call_id, "elicitation", call_id, name, {}, request)])

    with pytest.raises(asyncio.CancelledError):
        await registry.execute_batch([
            {"id": call_id, "function": {"name": "remote", "arguments": "{}"}}
            for call_id in ["cancel", "interrupt"]
        ], elicitation_callback=elicit)


@pytest.mark.asyncio
async def test_screenshot_follow_up_waits_for_all_results_and_activity_shares_selectively(
    monkeypatch, caplog,
) -> None:
    shared_data, private_data, upload = "a" * 512, "b" * 512, "c" * 512
    activities = []

    def respond(call_id, payload):
        if call_id == "call-2":
            if "elicitation_result" in payload:
                return {"result": "finished"}
            return {"elicitation_required": {"message": "Which?"}}
        data = shared_data if call_id == "call-0" else private_data
        return {"result": {"content": [
            {"type": "text", "text": "Screenshot 800x600"},
            {"type": "image", "mimeType": "image/png", "data": data},
        ]}}

    llm = FakeLLM([
        tool_delta(0, "remote", share_with_user=True),
        tool_delta(1, "remote", share_with_user=False),
        tool_delta(2, "remote"),
    ], "done")
    http = FakeHTTP([("remote", "always_allow")], respond)
    agent, _ = make_agent(
        monkeypatch, llm, http, on_tool_activity=activities.append,
        interrupt_on_user_input=True, debug=True,
    )
    user_image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{upload}"}}
    with pytest.raises(AgentInterruptedError, match="elicitation required"):
        await agent.run_sync([user_image])

    assert [m["role"] for m in agent.memory.messages] == ["user", "assistant", "tool", "tool"]
    assert activities[0].media == {"images": [{"mime_type": "image/png", "data": shared_data}]}
    assert activities[1].media is None
    assert activities[0].output == activities[1].output == {
        "ok": True, "text": "Screenshot attached.", "image": True,
    }

    assert await collect(agent.resume([ElicitationDecision("call-2", {"action": "accept"})])) == "done"
    sent = llm.requests[-1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "tool", "tool", "user"]
    assert [m["tool_call_id"] for m in sent[3:6]] == ["call-0", "call-1", "call-2"]
    assert all(json.loads(m["content"])["image"] for m in sent[3:5])
    assert sent[-1]["content"][1]["image_url"]["url"] == f"data:image/png;base64,{private_data}"
    assert agent.memory.messages[0]["content"] == [user_image]

    event_text = json.dumps(http.event_batches)
    assert "[base64 512 chars]" in event_text
    assert "[data-url " in event_text
    for raw in (shared_data, private_data, upload):
        assert raw not in event_text
        assert raw not in caplog.text


def test_redaction_preserves_inputs() -> None:
    data = "x" * 512
    result = {"nested": [{"image_base64": data}]}
    message = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}", "detail": "high"}},
    ]}
    assert redact_tool_result_for_log(result)["nested"][0]["image_base64"] == "[base64 512 chars]"
    redacted = redact_chat_message_for_log(message)
    assert redacted["content"][0]["image_url"]["url"].startswith("[data-url ")
    assert redacted["content"][0]["image_url"]["detail"] == "high"
    assert result["nested"][0]["image_base64"] == data
    assert message["content"][0]["image_url"]["url"].endswith(data)


@pytest.mark.asyncio
async def test_closing_outer_generator_closes_stream_and_flushes_once(monkeypatch) -> None:
    llm = FakeLLM("hello", "next")
    agent, http = make_agent(monkeypatch, llm)

    stream = agent.run("Start.")
    assert await stream.__anext__() == "hello"
    assert http.event_batches == []
    await stream.aclose()
    assert llm.closed_streams == 1
    assert len(http.event_batches) == 1
    assert await agent.run_sync("Again.") == "next"
    assert len(http.event_batches) == 2


@pytest.mark.asyncio
async def test_summary_prompt_replaces_image_urls(monkeypatch) -> None:
    llm = FakeLLM("done")
    agent, _ = make_agent(monkeypatch, llm, context_budget_tokens=1000)
    data_url = "data:image/png;base64," + "i" * 5000
    agent.memory.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_url}},
    ]})
    assert await agent.run_sync("Continue.") == "done"
    summary_prompt = llm.requests[0]["messages"][-1]["content"]
    assert "[image]" in summary_prompt
    assert data_url not in summary_prompt


@pytest.mark.asyncio
async def test_resume_validates_approval_decisions_before_running_custom_tools(monkeypatch) -> None:
    saved = []

    @tool(permission_mode="needs_approval")
    def save(value: int) -> None:
        saved.append(value)

    llm = FakeLLM([tool_delta(0, "save", value=1), tool_delta(1, "save", value=2)], "done")
    agent, _ = make_agent(monkeypatch, llm, interrupt_on_user_input=True, custom_tools=[save])
    with pytest.raises(AgentInterruptedError):
        await agent.run_sync("Save both.")
    first_decision = ApprovalDecision("call-0", True)
    with pytest.raises(RuntimeError, match="Missing approval decision for tool call call-1"):
        await collect(agent.resume([first_decision]))
    assert saved == []
    assert await collect(agent.resume([first_decision, ApprovalDecision("call-1", True)])) == "done"
    assert saved == [1, 2]


@pytest.mark.asyncio
async def test_agent_loop_error_redacts_message_history(monkeypatch) -> None:
    agent, http = make_agent(monkeypatch, FakeLLM())
    raw = "s" * 500
    image_url = f"data:image/png;base64,{raw}"
    with pytest.raises(IndexError):
        await agent.run_sync([{"type": "image_url", "image_url": {"url": image_url}}])
    error, = [event for event in http.event_batches[0] if event["type"] == "agent_loop_error"]
    message = error["data"]["messages"][-1]
    assert message["content"][0]["image_url"]["url"] == f"[data-url {len(image_url)} chars]"
    assert agent.memory.messages[-1]["content"][0]["image_url"]["url"] == image_url


@pytest.mark.asyncio
async def test_breaking_out_of_a_stream_does_not_block_the_next_run(monkeypatch) -> None:
    llm = FakeLLM("hello", "next")
    agent, http = make_agent(monkeypatch, llm)

    stream = agent.run("Start.")
    async for _ in stream:
        break
    # The abandoned stream is still open here; a new run must not be rejected.
    assert await agent.run_sync("Again.") == "next"
    await stream.aclose()
    assert len(http.event_batches) == 2
