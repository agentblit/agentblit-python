"""Remote AgentBlit tools + custom Python tools."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from typing import Any, Awaitable, Callable, Optional

import httpx
from pydantic import BaseModel, ConfigDict

from agentblit.types import (
    AgentBlitAgentConfig,
    AgentInterrupt,
    AgentInterruptedError,
    ApprovalCallback,
    ApprovalMeta,
    ElicitationCallback,
    ElicitationMeta,
    ElicitationRequest,
    ElicitationResult,
    GetAccessToken,
    ToolDefinition,
    ToolInterceptor,
)
from agentblit.utils import _with_callback_meta, function_to_tool_schema, json_dumps_safe

_logger = logging.getLogger("agentblit")

# Max elicitation rounds per remote call to prevent infinite loops.
_MAX_ELICITATION_ROUNDS = 10
_ApprovalCheck = Callable[[str, dict[str, Any], ApprovalMeta], Awaitable[bool]]
_Elicit = Callable[[str, ElicitationRequest, ElicitationMeta], Awaitable[ElicitationResult]]


class _AccessTokenError(Exception):
    """Message is safe to show the model; it never includes the token."""


class _AgentResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str = ""
    model: str = ""
    system_prompt: str = ""
    tools: list[dict[str, Any]] = []


def tool(
    fn: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    description: str = "",
    permission_mode: str = "always_allow",
    input_schema: Optional[dict[str, Any]] = None,
) -> Callable[..., Any]:
    """
    Mark a function as a custom tool.

    Use as ``@tool``, ``@tool(...)``, or ``tool(fn, ...)``. ``permission_mode`` is
    ``always_allow`` or ``needs_approval`` (same semantics as AgentBlit).
    Pass ``input_schema`` to override the schema inferred from the signature.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func._agentblit_tool_name = name or func.__name__  # type: ignore[attr-defined]
        func._agentblit_tool_description = description or (func.__doc__ or "").strip()  # type: ignore[attr-defined]
        func._agentblit_permission_mode = permission_mode  # type: ignore[attr-defined]
        func._agentblit_input_schema = input_schema  # type: ignore[attr-defined]
        return func

    if fn is not None:
        return decorator(fn)
    return decorator


class ToolRegistry:
    """
    Merges tools from AgentBlit ``GET /api/1.0/agent`` with locally registered functions.
    Local tools with the same name override remote definitions.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 30.0,
        session_id: str = "",
        interceptor: ToolInterceptor | None = None,
        get_access_token: GetAccessToken | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.session_id = session_id.strip()
        self._interceptor = interceptor
        self._get_access_token = get_access_token
        self._remote: dict[str, ToolDefinition] = {}
        self._custom: dict[str, ToolDefinition] = {}

    def _http_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout)

    def register(self, fn: Callable[..., Any]) -> None:
        """Register a decorated custom tool function."""
        name = getattr(fn, "_agentblit_tool_name", fn.__name__)
        description = getattr(fn, "_agentblit_tool_description", "") or (
            fn.__doc__ or ""
        ).strip()
        perm = getattr(fn, "_agentblit_permission_mode", "always_allow")
        explicit_schema = getattr(fn, "_agentblit_input_schema", None)
        schema = function_to_tool_schema(fn, explicit_schema)
        self._custom[name] = ToolDefinition(
            name=name,
            description=description,
            input_schema=schema,
            permission_mode=perm,
            handler=fn,
        )

    def _apply_remote_tools(self, tools: list[dict[str, Any]]) -> None:
        self._remote.clear()
        for t in tools:
            if t.get("type") != "function":
                continue
            fn = t.get("function")
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name") or "")
            if not name:
                continue
            perm = str(t.get("permission_mode", "always_allow"))
            self._remote[name] = ToolDefinition(
                name=name,
                description=str(fn.get("description", "")),
                input_schema=fn.get("parameters")
                or {"type": "object", "properties": {}},
                permission_mode=(
                    "needs_approval" if perm == "needs_approval" else "always_allow"
                ),
            )

    async def refresh_remote(self) -> AgentBlitAgentConfig:
        """Fetch agent config (including tools) from AgentBlit and merge into registry."""
        url = f"{self.base_url}/api/1.0/agent"
        headers = {"X-API-Key": self.api_key}
        params = {"session_id": self.session_id} if self.session_id else None
        try:
            async with self._http_client() as client:
                r = await client.get(url, headers=headers, params=params)
                r.raise_for_status()
                data = _AgentResponse.model_validate(r.json())
        except httpx.HTTPError as e:
            raise RuntimeError(
                f"AgentBlit request failed for GET {url!r}: {e}\n"
                "Check that the server is running and AGENTBLIT_URL matches the "
                "scheme (http vs https) and port."
            ) from e
        self._apply_remote_tools(data.tools)
        return AgentBlitAgentConfig(
            id=data.id,
            name=data.name,
            model=data.model,
            system_prompt=data.system_prompt,
            tools=data.tools,
        )

    def _merged(self) -> dict[str, ToolDefinition]:
        out = dict(self._remote)
        out.update(self._custom)
        return out

    def get_definition(self, name: str) -> Optional[ToolDefinition]:
        return self._merged().get(name)

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """OpenAI Chat Completions ``tools`` array."""
        tools: list[dict[str, Any]] = []
        for d in self._merged().values():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": d.name,
                        "description": d.description,
                        "parameters": d.input_schema,
                    },
                }
            )
        return tools

    async def _ensure_approval(
        self,
        definition: ToolDefinition,
        tool_name: str,
        arguments: dict[str, Any],
        approval_callback: _ApprovalCheck | None,
        tool_call_id: str,
    ) -> bool:
        if definition.permission_mode != "needs_approval":
            return True
        if approval_callback is not None:
            return await approval_callback(tool_name, arguments, {"tool_call_id": tool_call_id})

        def _ask() -> bool:
            ans = input(
                f'Approve tool "{tool_name}" with args {json_dumps_safe(arguments)}? [y/N]: '
            )
            return ans.strip().lower() in ("y", "yes")

        return await asyncio.to_thread(_ask)

    def _parse_tool_arguments(
        self, arguments_json: str
    ) -> tuple[dict[str, Any], Optional[str]]:
        try:
            arguments = json.loads(arguments_json) if arguments_json else {}
            if not isinstance(arguments, dict):
                return {}, "Invalid JSON arguments: expected an object"
            return arguments, None
        except json.JSONDecodeError as e:
            return {}, f"Invalid JSON arguments: {e}"

    async def execute(
        self,
        tool_call_id: str,
        tool_name: str,
        arguments_json: str,
        approval_callback: Optional[ApprovalCallback] = None,
        elicitation_callback: Optional[ElicitationCallback] = None,
    ) -> str:
        """Run one tool and return string content for the assistant ``tool`` message."""
        results = await self.execute_batch(
            [
                {
                    "id": tool_call_id,
                    "function": {"name": tool_name, "arguments": arguments_json},
                }
            ],
            approval_callback,
            elicitation_callback,
        )
        return results.get(tool_call_id, json_dumps_safe({"error": "No result for tool_call_id"}))

    async def execute_batch(
        self,
        tool_calls: list[dict[str, Any]],
        approval_callback: Optional[ApprovalCallback] = None,
        elicitation_callback: Optional[ElicitationCallback] = None,
        *,
        interrupt_on_approval: bool = False,
        preflight_approvals: bool = False,
    ) -> dict[str, str]:
        """
        Execute multiple tool calls in one round.

        Custom tools (inline handlers) run sequentially. Remote tools run concurrently,
        each with its own elicitation retry loop against ``POST /api/1.0/tools/call``.
        """
        results: dict[str, str] = {}
        remote_pending: list[tuple[dict[str, Any], dict[str, Any]]] = []
        prepared: list[tuple[dict[str, Any], ToolDefinition, dict[str, Any]]] = []
        approve: _ApprovalCheck | None = (
            _with_callback_meta(approval_callback) if approval_callback is not None else None
        )
        elicit: _Elicit | None = (
            _with_callback_meta(elicitation_callback) if elicitation_callback is not None else None
        )

        async def approved(
            call: dict[str, Any], definition: ToolDefinition, args: dict[str, Any]
        ) -> bool:
            call_id = str(call.get("id") or "")
            if await self._ensure_approval(definition, definition.name, args, approve, call_id):
                return True
            results[call_id] = json_dumps_safe({"error": "User denied approval for this tool call."})
            return False

        async def dispatch(
            call: dict[str, Any], definition: ToolDefinition, args: dict[str, Any]
        ) -> None:
            if definition.handler is None:
                remote_pending.append((call, args))
            else:
                call_id = str(call.get("id") or "")
                results[call_id] = await self._execute_custom_tool(definition.handler, args)

        for tool_call in tool_calls:
            tool_call_id = str(tool_call.get("id") or "")
            function = tool_call.get("function") or {}
            tool_name = str(function.get("name") or "")
            arguments_json = str(function.get("arguments") or "")

            arguments, parse_error = self._parse_tool_arguments(arguments_json)
            if parse_error is not None:
                results[tool_call_id] = json_dumps_safe({"error": parse_error})
                continue

            if self._interceptor is not None:
                mocked = self._interceptor({
                    "tool_call_id": tool_call_id, "tool_name": tool_name, "args": arguments,
                })
                if inspect.isawaitable(mocked):
                    mocked = await mocked
                if mocked is not None:
                    results[tool_call_id] = mocked if isinstance(mocked, str) else json_dumps_safe(mocked)
                    continue

            definition = self.get_definition(tool_name)
            if definition is None:
                results[tool_call_id] = json_dumps_safe(
                    {"error": f"Unknown tool: {tool_name}"}
                )
                continue

            if interrupt_on_approval or preflight_approvals:
                prepared.append((tool_call, definition, arguments))
            elif await approved(tool_call, definition, arguments):
                await dispatch(tool_call, definition, arguments)

        if interrupt_on_approval:
            interrupts = [
                _approval_interrupt(str(call.get("id") or ""), definition.name, args)
                for call, definition, args in prepared
                if definition.permission_mode == "needs_approval"
            ]
            if interrupts:
                raise AgentInterruptedError(interrupts, results)

        # On resume, validate all approval decisions before dispatching any pending calls.
        approved_calls = [call for call in prepared if await approved(*call)]
        for call in approved_calls:
            await dispatch(*call)

        if remote_pending:
            remote_results = await asyncio.gather(
                *(
                    self._execute_remote_tool_with_elicitation(
                        tool_call,
                        arguments,
                        elicit,
                    )
                    for tool_call, arguments in remote_pending
                ),
                return_exceptions=True,
            )
            interrupts = []
            other_error = None
            for outcome in remote_results:
                if isinstance(outcome, asyncio.CancelledError):
                    raise outcome
                if isinstance(outcome, AgentInterruptedError):
                    interrupts.extend(outcome.interrupts)
                    results.update(outcome.completed_tool_results or {})
                elif isinstance(outcome, BaseException):
                    other_error = outcome
                else:
                    tool_call_id, result = outcome
                    results[tool_call_id] = result
            if interrupts:
                raise AgentInterruptedError(interrupts, results)
            if other_error is not None:
                raise other_error

        return results

    def collect_approval_interrupts(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[AgentInterrupt]:
        """Describe calls whose registered definitions require approval."""
        interrupts = []
        for call in tool_calls:
            function = call.get("function") or {}
            tool_name = str(function.get("name") or "")
            definition = self.get_definition(tool_name)
            if definition is not None and definition.permission_mode == "needs_approval":
                args, _ = self._parse_tool_arguments(str(function.get("arguments") or ""))
                interrupts.append(_approval_interrupt(str(call.get("id") or ""), tool_name, args))
        return interrupts

    async def _access_token_headers(self) -> dict[str, str]:
        """
        ``Authorization`` header with a fresh end-user token, or no header without one.

        Errors become tool results (memory, analytics), so they must never include
        the token or the callback's own error text.
        """
        if self._get_access_token is None:
            return {}
        try:
            value = self._get_access_token()
            token = await value if inspect.isawaitable(value) else value
        except Exception:
            # Do not log the exception: auth errors can carry tokens or credentials.
            _logger.error("get_access_token failed. The tool call was not sent.")
            raise _AccessTokenError("Could not get the user's access token.") from None
        if token is None:
            return {}
        token = token.strip() if isinstance(token, str) else None
        if token == "":
            return {}
        if token is None or not re.fullmatch(r"[\x21-\x7e]+", token):
            raise _AccessTokenError("The user's access token is not a valid string.")
        return {"Authorization": f"Bearer {token}"}

    async def _execute_remote_tool_with_elicitation(
        self,
        tool_call: dict[str, Any],
        arguments: dict[str, Any],
        elicitation_callback: _Elicit | None,
    ) -> tuple[str, str]:
        """
        Execute one remote tool call, retrying when the server returns
        ``elicitation_required``. The loop exits on a final result or error, or
        after the user declines/cancels and the follow-up call completes.
        """
        tool_call_id = str(tool_call.get("id") or "")
        function = tool_call.get("function") or {}
        tool_name = str(function.get("name") or "")
        url = f"{self.base_url}/api/1.0/tools/call"
        pending_elicitation_result: Optional[ElicitationResult] = None

        for _ in range(_MAX_ELICITATION_ROUNDS + 1):
            payload: dict[str, Any] = {
                "tool_calls": [
                    {
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json_dumps_safe(arguments),
                        },
                    }
                ]
            }
            if self.session_id:
                payload["session_id"] = self.session_id
            if pending_elicitation_result is not None:
                payload["elicitation_result"] = pending_elicitation_result

            try:
                auth_headers = await self._access_token_headers()
                async with self._http_client() as client:
                    response = await client.post(
                        url,
                        headers={
                            **auth_headers,
                            "X-API-Key": self.api_key,
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                    response.raise_for_status()
                    try:
                        data = response.json()
                    except ValueError as exc:
                        return tool_call_id, json_dumps_safe(
                            {"error": f"Invalid JSON response: {exc}"}
                        )
            except _AccessTokenError as exc:
                return tool_call_id, json_dumps_safe({"error": str(exc)})
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else "n/a"
                reason = getattr(exc.response, "reason_phrase", "") if exc.response else ""
                return tool_call_id, json_dumps_safe(
                    {
                        "error": (
                            f"AgentBlit request failed for POST '{url}': {status} {reason}".rstrip()
                        )
                    }
                )
            except httpx.HTTPError as exc:
                return tool_call_id, json_dumps_safe({"error": str(exc)})

            row = next(
                (
                    item
                    for item in (data.get("results") or [])
                    if item.get("tool_call_id") == tool_call_id
                ),
                None,
            )
            if row is None:
                return tool_call_id, json_dumps_safe(
                    {"error": "No result for tool_call_id"}
                )

            elicitation_required = row.get("elicitation_required")
            if elicitation_required:
                if elicitation_callback is None:
                    pending_elicitation_result = {"action": "cancel"}
                    continue
                elicit_result = await elicitation_callback(
                    tool_name,
                    elicitation_required,
                    {"tool_call_id": tool_call_id, "args": arguments},
                )
                pending_elicitation_result = elicit_result
                continue

            if "error" in row:
                return tool_call_id, json_dumps_safe({"error": row.get("error")})
            if "result" in row:
                return tool_call_id, json_dumps_safe(row.get("result"))
            return tool_call_id, json_dumps_safe(
                {"error": "Missing result or error for tool_call_id"}
            )

        return tool_call_id, json_dumps_safe(
            {"error": "Exceeded max elicitation rounds"}
        )

    async def _execute_custom_tool(
        self,
        handler: Callable[..., Any],
        arguments: dict[str, Any],
    ) -> str:
        try:
            try:
                result = handler(**arguments)
            except TypeError:
                result = handler(arguments)
            if inspect.isawaitable(result):
                result = await result
            return json_dumps_safe(result)
        except Exception as exc:
            return json_dumps_safe({"error": str(exc)})


def _approval_interrupt(tool_call_id: str, tool_name: str, args: dict[str, Any]) -> AgentInterrupt:
    return AgentInterrupt(
        id=tool_call_id, kind="approval", tool_call_id=tool_call_id, tool_name=tool_name, args=args,
    )
