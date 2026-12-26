"""Agent: streaming LLM loop with AgentBlit tools and memory summarization."""

from __future__ import annotations

import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, AsyncIterator, Awaitable, Callable, List, Optional, Sequence

import httpx
from openai import AsyncOpenAI

from agentblit.memory import DEFAULT_CONTEXT_BUDGET_TOKENS, ChatMemory
from agentblit.tools import ToolRegistry
from agentblit.types import (
    AgentConfig,
    AgentInterrupt,
    AgentInterruptDecision,
    AgentInterruptedError,
    AgentRunInput,
    AgentToolActivity,
    ApprovalCallback,
    ApprovalDecision,
    ApprovalMeta,
    ChatMessageContent,
    ElicitationCallback,
    ElicitationDecision,
    ElicitationMeta,
    ElicitationRequest,
    ElicitationResult,
    OpenAIInputContentPart,
    ToolActivityImage,
    GetAccessToken,
    ToolInterceptor,
)
from agentblit.utils import (
    DebugLogger,
    _with_callback_meta,
    json_dumps_safe,
    parse_tool_result_media,
    redact_chat_message_for_log,
    redact_tool_result_for_log,
)

_VENDOR_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}

_DEFAULT_TOOL_USAGE_INSTRUCTION = (
    "Use tools when they help answer accurately."
)

# Matches POST /api/events/batch MAX_BATCH on the AgentBlit API.
_MAX_EVENTS_PER_BATCH = 100


def _resolve_vendor_and_model(model: str) -> tuple[str, str]:
    """Split `vendor/model` and validate both parts are present."""
    model = model.strip()
    if not model:
        raise ValueError(
            "model must be in the format 'vendor/model', for example "
            "'openai/gpt-4o-mini' or 'openrouter/openai/gpt-4o-mini'"
        )
    if "/" not in model:
        raise ValueError(
            "model must be in the format 'vendor/model', for example "
            "'openai/gpt-4o-mini' or 'openrouter/openai/gpt-4o-mini'"
        )

    vendor, provider_model = model.split("/", 1)
    vendor = vendor.strip().lower()
    provider_model = provider_model.strip()
    if not vendor or not provider_model:
        raise ValueError(
            "model must be in the format 'vendor/model', for example "
            "'openai/gpt-4o-mini' or 'openrouter/openai/gpt-4o-mini'"
        )
    return vendor, provider_model


def _resolve_llm_url(vendor: str) -> str:
    try:
        return _VENDOR_BASE_URLS[vendor]
    except KeyError as exc:
        supported = ", ".join(sorted(_VENDOR_BASE_URLS.keys()))
        raise ValueError(
            f"Unsupported model vendor '{vendor}'. Supported vendors: {supported}."
        ) from exc


def _format_messages_for_summary(messages: list[dict[str, Any]]) -> str:
    """Human-readable dump of message list for summarization prompts."""
    parts: list[str] = []
    for i, m in enumerate(messages):
        role = m.get("role", "?")
        if role == "assistant" and m.get("tool_calls"):
            tc = m["tool_calls"]
            parts.append(f"[{i}] assistant (tool_calls): {json_dumps_safe(tc)}")
            continue
        content = m.get("content")
        if role == "tool" and isinstance(content, str):
            content = parse_tool_result_media(content).tool_content
        content = _serialize_content_for_summary(content)
        parts.append(f"[{i}] {role}: {content}")
    return "\n".join(parts)


def _serialize_content_for_summary(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                parts.append("[unsupported_content_part]")
                continue
            part_type = part.get("type")
            if part_type == "text":
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
                else:
                    parts.append("[invalid_text_part]")
                continue
            if part_type == "image_url":
                parts.append("[image]")
                continue
            if part_type == "file":
                file_payload = part.get("file")
                if isinstance(file_payload, dict):
                    file_ref = (
                        file_payload.get("file_id")
                        or file_payload.get("filename")
                        or "inline_data"
                    )
                    parts.append(f"[file: {file_ref}]")
                else:
                    parts.append("[invalid_file_part]")
                continue
            parts.append("[unsupported_content_part]")
        return " ".join(parts).strip()
    return str(content)


def _validate_input_content_parts(
    parts: list[OpenAIInputContentPart],
) -> list[OpenAIInputContentPart]:
    for part in parts:
        part_type = part.get("type")
        if part_type == "text":
            if not isinstance(part.get("text"), str):
                raise ValueError(
                    "Text content part must include a string 'text' field."
                )
            continue
        if part_type == "image_url":
            payload = part.get("image_url")
            if (
                not isinstance(payload, dict)
                or not isinstance(payload.get("url"), str)
            ):
                raise ValueError(
                    "Image content part must include image_url.url as a string."
                )
            continue
        if part_type == "file":
            payload = part.get("file")
            has_file_id = isinstance(payload, dict) and bool(payload.get("file_id"))
            has_file_data = isinstance(payload, dict) and bool(
                payload.get("file_data")
            )
            if not (has_file_id or has_file_data):
                raise ValueError(
                    "File content part must include at least one of file.file_id or file.file_data."
                )
            continue
        raise ValueError(
            "Unsupported content part type. Supported types: text, image_url, file."
        )
    return parts


def _normalize_run_input(user_input: AgentRunInput) -> ChatMessageContent:
    if isinstance(user_input, str):
        return user_input
    if isinstance(user_input, list):
        return _validate_input_content_parts(user_input)
    if isinstance(user_input, dict):
        content = user_input.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return _validate_input_content_parts(content)
    raise ValueError(
        "run input must be a string, a list of OpenAI content parts, or an object with a content field."
    )


class Agent:
    """
    High-level agent with OpenAI-compatible chat, AgentBlit remote tools, optional
    custom tools, streaming responses, and summarization-based memory.
    """

    def __init__(
        self,
        api_key: str,
        agentblit_url: str = "https://console.agentblit.com",
        agentblit_api_key: str = "",
        model: Optional[str] = None,
        context_budget_tokens: int = DEFAULT_CONTEXT_BUDGET_TOKENS,
        debug: bool = False,
        timeout: float = 30.0,
        approval_callback: Optional[ApprovalCallback] = None,
        elicitation_callback: Optional[ElicitationCallback] = None,
        custom_tools: Optional[List[Callable[..., Any]]] = None,
        max_tool_rounds: int = 100,
        session_id: Optional[str] = None,
        interrupt_on_user_input: bool = False,
        on_tool_activity: Callable[[AgentToolActivity], None] | None = None,
        tool_interceptor: ToolInterceptor | None = None,
        get_access_token: GetAccessToken | None = None,
    ) -> None:
        agentblit_key = agentblit_api_key.strip()
        if not agentblit_key:
            raise ValueError("agentblit_api_key is required")
        if max_tool_rounds < 1:
            raise ValueError("max_tool_rounds must be at least 1")
        self.api_key = api_key
        self.timeout = timeout
        self.approval_callback = approval_callback
        self.elicitation_callback = elicitation_callback
        self.interrupt_on_user_input = interrupt_on_user_input
        self.on_tool_activity = on_tool_activity
        self._approved_pending: set[str] = set()
        self.max_tool_rounds = max_tool_rounds
        self._model_override = model.strip() if model and model.strip() else None
        self.vendor = ""
        self.model = ""
        self.llm_url = ""
        self.system_prompt = ""
        self._client: Optional[AsyncOpenAI] = None
        self._initialized = False
        self.session_id = (session_id or "").strip() or str(uuid.uuid4())

        self._tools = ToolRegistry(
            base_url=agentblit_url,
            api_key=agentblit_key,
            timeout=timeout,
            session_id=self.session_id,
            interceptor=tool_interceptor,
            get_access_token=get_access_token,
        )
        if custom_tools:
            for fn in custom_tools:
                self._tools.register(fn)

        self._memory = ChatMemory(
            context_budget_tokens=context_budget_tokens,
            summarize_fn=self._summarize_older_messages,
        )
        self._debug = DebugLogger(enabled=debug)
        self.agent_id = ""
        self._event_base_url = agentblit_url.rstrip("/")
        self._event_api_key = agentblit_key
        self._pending_custom_events: list[dict[str, Any]] = []
        self._active_run_events: Optional[list[dict[str, Any]]] = None
        self._agent_init_sent = False
        self._tools_signature: Optional[str] = None
        self.config: Optional[AgentConfig] = None

    async def _ensure_initialized(self) -> None:
        """Load model, system prompt, agent id, and tools from AgentBlit."""
        remote = await self._tools.refresh_remote()
        if not self._initialized:
            model_input = self._model_override or remote.model
            if not model_input.strip():
                raise ValueError(
                    "No model configured; set model in AgentBlit or pass model to Agent()."
                )
            self.agent_id = remote.id.strip()
            if not self.agent_id:
                raise ValueError(
                    "AgentBlit agent response is missing id; "
                    "check your AgentBlit API key and agent configuration."
                )
            self.vendor, self.model = _resolve_vendor_and_model(model_input)
            self.llm_url = _resolve_llm_url(self.vendor)
            self.system_prompt = remote.system_prompt.strip() or _DEFAULT_TOOL_USAGE_INSTRUCTION
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.llm_url,
                timeout=self.timeout,
            )
            self.config = AgentConfig(
                model=self.model,
                vendor=self.vendor,
                llm_url=self.llm_url,
                agentblit_url=self._event_base_url,
                system_prompt=self.system_prompt,
                context_budget_tokens=self._memory.context_budget_tokens,
                debug=self._debug.enabled,
                timeout=self.timeout,
                agent_id=self.agent_id,
                session_id=self.session_id,
            )
            self._initialized = True

    @staticmethod
    def _event_timestamp() -> str:
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    def _make_event(
        self,
        *,
        event_type: str,
        data: Any,
        tokens: int = 0,
        latency_ms: int = 0,
    ) -> dict[str, Any]:
        return {
            "id": f"evt_{uuid.uuid4().hex}",
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "timestamp": self._event_timestamp(),
            "type": event_type,
            "data": data,
            "tokens": max(0, int(tokens)),
            "latency_ms": max(0, int(latency_ms)),
        }

    def track(self, event_type: str, properties: dict[str, Any]) -> None:
        """
        Queue a custom analytics event for the next run() or resume() batch.
        """
        self._pending_custom_events.append(
            self._make_event(event_type=event_type, data=properties)
        )

    async def _flush_events(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        url = f"{self._event_base_url}/api/events/batch"
        headers = {
            "X-API-Key": self._event_api_key,
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                for offset in range(0, len(events), _MAX_EVENTS_PER_BATCH):
                    chunk = events[offset : offset + _MAX_EVENTS_PER_BATCH]
                    event_types = [str(evt.get("type", "unknown")) for evt in chunk]
                    self._debug.log(
                        "Event batch send start url=%s count=%s types=%s",
                        url,
                        len(chunk),
                        ",".join(event_types),
                    )
                    try:
                        response = await client.post(
                            url,
                            headers=headers,
                            json={"events": chunk},
                        )
                        response.raise_for_status()
                        self._debug.log(
                            "Event batch send success status=%s count=%s",
                            response.status_code,
                            len(chunk),
                        )
                    except httpx.HTTPStatusError as exc:
                        status = exc.response.status_code
                        body_preview = ""
                        try:
                            body_preview = exc.response.text[:1000]
                        except Exception:
                            body_preview = "<unavailable>"
                        self._debug.log(
                            "Failed to send events batch: %s status=%s body=%s",
                            exc,
                            status,
                            body_preview,
                        )
                    except httpx.HTTPError as exc:
                        response = getattr(exc, "response", None)
                        status = getattr(response, "status_code", "n/a")
                        body_preview = ""
                        if response is not None:
                            try:
                                body_preview = response.text[:1000]
                            except Exception:
                                body_preview = "<unavailable>"
                        self._debug.log(
                            "Failed to send events batch: %s status=%s body=%s",
                            exc,
                            status,
                            body_preview,
                        )
                    except Exception as exc:
                        self._debug.log("Unexpected event flush error: %s", exc)
        except Exception as exc:
            self._debug.log("Unexpected event flush error: %s", exc)

    @staticmethod
    def _extract_llm_event_messages(
        llm_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Keep llm_call event payload compact:
        - always include only the last message
        - if memory was summarized, include summary + last message
        - never include the primary system prompt
        """
        if not llm_messages:
            return []
        summary_msg: Optional[dict[str, Any]] = None
        for msg in llm_messages:
            if (
                msg.get("role") == "system"
                and isinstance(msg.get("content"), str)
                and msg["content"].startswith("Summary of earlier conversation:")
            ):
                summary_msg = msg
                break
        last_msg = llm_messages[-1]
        picked = [last_msg] if summary_msg is None or summary_msg is last_msg else [
            summary_msg, last_msg,
        ]
        return [redact_chat_message_for_log(message) for message in picked]

    async def _build_agent_loop_error_data(self, exc: BaseException) -> dict[str, Any]:
        data: dict[str, Any] = {
            "error": str(exc),
        }
        try:
            messages = await self._memory.build_messages_for_llm(
                self.system_prompt
            )
        except Exception as memory_exc:
            messages = self._memory.messages
            data["messages_build_error"] = str(memory_exc)
        data["messages"] = [redact_chat_message_for_log(message) for message in messages]
        try:
            data["tools"] = self._tools.to_openai_tools()
        except Exception as tools_exc:
            data["tools"] = []
            data["tools_error"] = str(tools_exc)
        return data

    async def _summarize_older_messages(
        self, older: list[dict[str, Any]]
    ) -> str:
        """Compress older turns using the same LLM (non-streaming)."""
        text = _format_messages_for_summary(older)
        self._debug.log("Summarizing %s older messages", len(older))
        assert self._client is not None
        llm_started_at = time.perf_counter()
        resp = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize the conversation excerpt below for use as memory. "
                        "Preserve key facts, decisions, and tool outcomes. Be concise."
                    ),
                },
                {"role": "user", "content": text},
            ],
            temperature=0.2,
            timeout=self.timeout,
        )
        usage = getattr(resp, "usage", None)
        llm_usage: Optional[dict[str, Any]] = None
        total_tokens = 0
        if usage is not None:
            if hasattr(usage, "model_dump"):
                llm_usage = usage.model_dump(exclude_none=True)
            elif isinstance(usage, dict):
                llm_usage = usage
            total = getattr(usage, "total_tokens", None)
            if isinstance(llm_usage, dict) and total is None:
                total = llm_usage.get("total_tokens")
            if total is not None:
                total_tokens = int(total)
        content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
        response_data: dict[str, Any] = {"content": content}
        if llm_usage is not None:
            response_data["usage"] = llm_usage
        if self._active_run_events is not None:
            self._active_run_events.append(
                self._make_event(
                    event_type="llm_call",
                    data={
                        "source": "memory_summarize",
                        "request": {"model": self.model, "stream": False},
                        "response": response_data,
                    },
                    tokens=total_tokens,
                    latency_ms=int((time.perf_counter() - llm_started_at) * 1000),
                )
            )
        return content

    def register_tool(self, fn: Callable[..., Any]) -> None:
        """Register an additional custom tool (decorated with ``@tool``)."""
        self._tools.register(fn)

    @asynccontextmanager
    async def _run_events(self) -> AsyncIterator[list[dict[str, Any]]]:
        events = list(self._pending_custom_events)
        self._pending_custom_events.clear()
        self._active_run_events = events
        try:
            yield events
        except AgentInterruptedError:
            raise
        except Exception as exc:
            events.append(
                self._make_event(
                    event_type="agent_loop_error",
                    data=await self._build_agent_loop_error_data(exc),
                )
            )
            raise
        finally:
            self._debug.log("Queueing event flush count=%s", len(events))
            try:
                await self._flush_events(events)
            finally:
                # A newer run may own this if the caller abandoned an earlier stream.
                if self._active_run_events is events:
                    self._active_run_events = None

    async def run(self, user_input: AgentRunInput) -> AsyncGenerator[str, None]:
        """Run one user turn and yield text deltas from the model."""
        async with self._run_events() as events:
            user_message = {"role": "user", "content": _normalize_run_input(user_input)}
            self._approved_pending.clear()
            self._memory.append(user_message)
            await self._ensure_initialized()
            openai_tools = self._tools.to_openai_tools()
            tools_signature = json.dumps(openai_tools, sort_keys=True)
            if not self._agent_init_sent:
                events.append(
                    self._make_event(
                        event_type="agent_init",
                        data={
                            "system_prompt": self.system_prompt,
                            "tools": openai_tools,
                        },
                    )
                )
                self._agent_init_sent = True
                self._tools_signature = tools_signature
            elif tools_signature != self._tools_signature:
                events.append(
                    self._make_event(
                        event_type="tools_updated",
                        data={"tools": openai_tools},
                    )
                )
                self._tools_signature = tools_signature

            events.append(
                self._make_event(
                    event_type="user_prompt",
                    data={
                        "request": {"message": redact_chat_message_for_log(user_message)["content"]},
                        "response": None,
                    },
                )
            )
            loop = self._run_loop(events)
            try:
                async for chunk in loop:
                    yield chunk
            finally:
                await loop.aclose()

    async def resume(
        self, decisions: Sequence[AgentInterruptDecision]
    ) -> AsyncGenerator[str, None]:
        """Resume the pending tool round and continue streaming the same turn."""
        async with self._run_events() as events:
            await self._ensure_initialized()
            pending = self.get_pending_tool_calls()
            if not pending:
                raise RuntimeError(
                    "resume() requires an assistant message with pending tool_calls in memory"
                )

            approvals = {
                decision.tool_call_id: decision.approved
                for decision in decisions if isinstance(decision, ApprovalDecision)
            }
            elicitations = {
                decision.tool_call_id: decision.result
                for decision in decisions if isinstance(decision, ElicitationDecision)
            }
            default_elicitation = self._make_elicitation_callback(events)

            async def approve(
                tool_name: str, args: dict[str, Any], meta: ApprovalMeta
            ) -> bool:
                call_id = meta["tool_call_id"]
                if call_id in approvals:
                    if approvals[call_id]:
                        self._approved_pending.add(call_id)
                    return approvals[call_id]
                if call_id in self._approved_pending:
                    return True
                raise RuntimeError(f"Missing approval decision for tool call {call_id} ({tool_name})")

            async def elicit(
                tool_name: str, request: ElicitationRequest, meta: ElicitationMeta
            ) -> ElicitationResult:
                call_id = meta["tool_call_id"]
                if call_id in elicitations:
                    return elicitations.pop(call_id)
                if default_elicitation is not None:
                    return await default_elicitation(tool_name, request, meta)
                return {"action": "cancel"}

            await self._execute_tool_round(pending, events, approve, elicit)
            loop = self._run_loop(events)
            try:
                async for chunk in loop:
                    yield chunk
            finally:
                await loop.aclose()

    def get_pending_tool_calls(self) -> list[dict[str, Any]]:
        """Return calls on the latest assistant tool round missing a result."""
        satisfied: set[str] = set()
        for message in reversed(self._memory.messages):
            role = message.get("role")
            if role == "tool" and isinstance(message.get("tool_call_id"), str):
                satisfied.add(message["tool_call_id"])
                continue
            if role == "assistant":
                return [
                    call for call in message.get("tool_calls") or []
                    if call["id"] not in satisfied
                ]
            if role == "user":
                break
        return []

    def close_dangling_tool_calls(
        self, reason: str = "The user moved on before this tool call was resolved."
    ) -> list[dict[str, Any]]:
        """Write error results for any open tool calls and return those calls."""
        closed = []
        updated = []
        messages = self._memory.messages
        for index, message in enumerate(messages):
            updated.append(message)
            if message.get("role") != "assistant" or not message.get("tool_calls"):
                continue
            satisfied = set()
            next_index = index + 1
            while next_index < len(messages) and messages[next_index].get("role") == "tool":
                satisfied.add(messages[next_index].get("tool_call_id"))
                next_index += 1
            for call in message["tool_calls"]:
                if call["id"] in satisfied:
                    continue
                updated.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json_dumps_safe({"error": reason}),
                })
                self._approved_pending.discard(call["id"])
                closed.append(call)

        if closed:
            self._memory.replace(updated)
            self._flush_screenshot_follow_ups()
        return closed

    def _make_elicitation_callback(self, events: list[dict[str, Any]]) -> (
        Callable[[str, ElicitationRequest, ElicitationMeta], Awaitable[ElicitationResult]] | None
    ):
        callback = self.elicitation_callback
        if callback is None and not self.interrupt_on_user_input:
            return None
        elicit = _with_callback_meta(callback) if callback is not None else None

        async def instrumented(
            tool_name: str, request: ElicitationRequest, meta: ElicitationMeta
        ) -> ElicitationResult:
            started_at = time.perf_counter()
            events.append(
                self._make_event(
                    event_type="elicitation_request",
                    data={"tool_name": tool_name, "request": redact_tool_result_for_log(request)},
                )
            )
            if self.interrupt_on_user_input:
                call_id = meta["tool_call_id"]
                raise AgentInterruptedError([
                    AgentInterrupt(
                        id=call_id,
                        kind="elicitation",
                        tool_call_id=call_id,
                        tool_name=tool_name,
                        args=meta["args"],
                        elicitation=request,
                    )
                ])

            assert elicit is not None
            result = await elicit(tool_name, request, meta)
            events.append(
                self._make_event(
                    event_type="elicitation_response",
                    data={"tool_name": tool_name, "result": redact_tool_result_for_log(result)},
                    latency_ms=int((time.perf_counter() - started_at) * 1000),
                )
            )
            return result

        return instrumented

    async def _execute_tool_round(
        self,
        tool_calls: list[dict[str, Any]],
        events: list[dict[str, Any]],
        approval_callback: ApprovalCallback | None = None,
        elicitation_callback: ElicitationCallback | None = None,
    ) -> None:
        resuming = approval_callback is not None
        interrupt_on_approval = self.interrupt_on_user_input and not resuming
        if not self.interrupt_on_user_input and not resuming:
            approval_callback = self.approval_callback
        if elicitation_callback is None:
            elicitation_callback = self._make_elicitation_callback(events)

        started_at = time.perf_counter()
        try:
            results = await self._tools.execute_batch(
                tool_calls, approval_callback, elicitation_callback,
                interrupt_on_approval=interrupt_on_approval,
                preflight_approvals=resuming,
            )
        except AgentInterruptedError as exc:
            if exc.completed_tool_results:
                self._record_tool_results(
                    tool_calls, exc.completed_tool_results, events,
                    int((time.perf_counter() - started_at) * 1000), fill_missing=False,
                )
            raise

        self._record_tool_results(
            tool_calls, results, events, int((time.perf_counter() - started_at) * 1000),
        )

    def _record_tool_results(
        self,
        tool_calls: list[dict[str, Any]],
        results: dict[str, str],
        events: list[dict[str, Any]],
        latency_ms: int,
        *,
        fill_missing: bool = True,
    ) -> None:
        activities = []
        for call in tool_calls:
            call_id = call["id"]
            result = results.get(call_id)
            if result is None:
                if not fill_missing:
                    continue
                result = json_dumps_safe({"error": "No result for tool_call_id"})
            try:
                parsed = json.loads(result)
            except json.JSONDecodeError:
                parsed = {"raw": result}

            redacted = redact_tool_result_for_log(parsed)
            self._debug.log_tool_result(call_id, True, json_dumps_safe(redacted))
            events.append(self._make_event(
                event_type="tool_call",
                data={"request": call, "response": redacted},
                latency_ms=latency_ms,
            ))
            tool_content, image_message = parse_tool_result_media(result)
            self._memory.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result if image_message else tool_content,
            })
            self._approved_pending.discard(call_id)
            if self.on_tool_activity is None:
                continue

            try:
                tool_input = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                tool_input = {}
            error = parsed.get("error") if isinstance(parsed, dict) else None
            images: list[ToolActivityImage] = []
            if image_message and isinstance(tool_input, dict) and tool_input.get("share_with_user") is True:
                for part in image_message:
                    if part["type"] == "image_url":
                        match = re.fullmatch(r"data:([^;]+);base64,(.+)", part["image_url"]["url"], re.S)
                        if match:
                            images.append({"mime_type": match[1], "data": match[2]})
            activities.append(AgentToolActivity(
                tool_call_id=call_id,
                tool_name=call["function"]["name"],
                input=tool_input,
                output={"ok": True, "text": "Screenshot attached.", "image": True}
                if image_message else parsed,
                denied=isinstance(error, str) and "User denied approval" in error,
                media={"images": images} if images else None,
            ))

        self._flush_screenshot_follow_ups()
        if self.on_tool_activity is not None:
            for activity in activities:
                self.on_tool_activity(activity)

    def _flush_screenshot_follow_ups(self) -> None:
        """Attach the latest screenshot after all results for the round."""
        if self.get_pending_tool_calls():
            return
        latest = None
        for message in reversed(self._memory.messages):
            if message.get("role") in {"assistant", "user"}:
                break
            content = message.get("content")
            if message.get("role") != "tool" or not isinstance(content, str):
                continue
            tool_content, image_message = parse_tool_result_media(content)
            if image_message:
                message["content"] = tool_content
                if latest is None:
                    latest = image_message

        if latest is not None:
            self._memory.drop_screenshot_follow_ups()
            self._memory.append({"role": "user", "content": latest})

    async def _run_loop(self, events: list[dict[str, Any]]) -> AsyncGenerator[str, None]:
        openai_tools = self._tools.to_openai_tools()
        for _ in range(self.max_tool_rounds):
            messages = await self._memory.build_messages_for_llm(self.system_prompt)
            self._debug.log_llm_request(
                self.model, len(messages), len(openai_tools)
            )

            llm_request_data: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "stream": True,
            }
            llm_event_request_data: dict[str, Any] = {
                "model": self.model,
                "messages": self._extract_llm_event_messages(messages),
                "stream": True,
            }
            if openai_tools:
                llm_request_data["tools"] = openai_tools

            kwargs: dict[str, Any] = dict(llm_request_data)
            kwargs["timeout"] = self.timeout
            if self.vendor in {"openai", "openrouter"}:
                kwargs["stream_options"] = {"include_usage": True}

            llm_started_at = time.perf_counter()
            assert self._client is not None
            stream = await self._client.chat.completions.create(**kwargs)

            content_parts: list[str] = []
            tool_calls_map: dict[int, dict[str, str]] = {}
            finish_reason: Optional[str] = None
            llm_total_tokens = 0
            llm_usage: Optional[dict[str, Any]] = None

            try:
                async for chunk in stream:
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        if hasattr(usage, "model_dump"):
                            llm_usage = usage.model_dump(exclude_none=True)
                        elif isinstance(usage, dict):
                            llm_usage = usage
                        total = getattr(usage, "total_tokens", None)
                        if isinstance(llm_usage, dict) and total is None:
                            total = llm_usage.get("total_tokens")
                        if total is not None:
                            llm_total_tokens = int(total)
                    if not chunk.choices:
                        continue
                    ch = chunk.choices[0]
                    if ch.finish_reason:
                        finish_reason = ch.finish_reason
                    delta = ch.delta
                    if delta is None:
                        continue
                    if delta.content:
                        content_parts.append(delta.content)
                        yield delta.content
                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            idx = tc.index if tc.index is not None else 0
                            if idx not in tool_calls_map:
                                tool_calls_map[idx] = {
                                    "id": "",
                                    "name": "",
                                    "arguments": "",
                                }
                            if tc.id:
                                tool_calls_map[idx]["id"] = tc.id
                            if tc.function:
                                if tc.function.name:
                                    tool_calls_map[idx]["name"] = tc.function.name
                                if tc.function.arguments:
                                    tool_calls_map[idx]["arguments"] += (
                                        tc.function.arguments
                                    )
            finally:
                close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
                if close is not None:
                    await close()

            assistant_content = "".join(content_parts) or None
            llm_latency_ms = int((time.perf_counter() - llm_started_at) * 1000)

            # Reconstruct tool_calls in index order
            sorted_idxs = sorted(tool_calls_map.keys())
            oai_tool_calls: list[dict[str, Any]] = []
            for idx in sorted_idxs:
                tc = tool_calls_map[idx]
                oai_tool_calls.append(
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"] or "{}",
                        },
                    }
                )

            response_data: dict[str, Any] = {
                "finish_reason": finish_reason,
                "content": assistant_content,
                "tool_calls": oai_tool_calls,
            }
            if llm_usage is not None:
                response_data["usage"] = llm_usage

            events.append(
                self._make_event(
                    event_type="llm_call",
                    data={
                        "request": llm_event_request_data,
                        "response": response_data,
                    },
                    tokens=llm_total_tokens,
                    latency_ms=llm_latency_ms,
                )
            )

            if finish_reason == "tool_calls" or oai_tool_calls:
                self._debug.log_tool_calls(oai_tool_calls)

                self._memory.append(
                    {
                        "role": "assistant",
                        "content": assistant_content,
                        "tool_calls": oai_tool_calls,
                    }
                )

                await self._execute_tool_round(oai_tool_calls, events)
                continue

            self._memory.append({"role": "assistant", "content": assistant_content or ""})
            return

        raise RuntimeError(
            f"Exceeded max_tool_rounds ({self.max_tool_rounds}); "
            "increase max_tool_rounds or simplify the task."
        )

    async def run_sync(self, user_input: AgentRunInput) -> str:
        """
        Run the agent to completion and return the full assistant text.

        Same behavior as iterating :meth:`run`; use when incremental output is not needed.
        """
        text = ""
        async for chunk in self.run(user_input):
            text += chunk
        return text

    @property
    def memory(self) -> ChatMemory:
        return self._memory
