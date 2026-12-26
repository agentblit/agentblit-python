"""Core types for the AgentBlit SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Optional, TypedDict


@dataclass
class ToolDefinition:
    """A tool exposed to the LLM (remote AgentBlit or custom)."""

    name: str
    description: str
    input_schema: dict[str, Any]
    permission_mode: str = "always_allow"  # always_allow | needs_approval
    output_schema: Optional[dict[str, Any]] = None
    # If set, tool is executed locally instead of via AgentBlit API
    handler: Optional[Callable[..., Any]] = None


@dataclass
class AgentBlitAgentConfig:
    """Agent configuration returned by AgentBlit ``GET /api/1.0/agent``."""

    id: str
    name: str
    model: str
    system_prompt: str
    tools: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AgentConfig:
    """Configuration snapshot for Agent (optional introspection / tests)."""

    model: str
    vendor: str
    llm_url: str
    agentblit_url: str
    system_prompt: str
    context_budget_tokens: int
    debug: bool
    timeout: float
    agent_id: str
    session_id: str


class ApprovalMeta(TypedDict):
    tool_call_id: str


class ElicitationMeta(ApprovalMeta):
    args: dict[str, Any]


ApprovalCallback = (
    Callable[[str, dict[str, Any]], Awaitable[bool]]
    | Callable[[str, dict[str, Any], ApprovalMeta], Awaitable[bool]]
)

# Summarize older messages for memory compression
SummarizeFn = Callable[[list[dict[str, Any]]], Awaitable[str]]

JSONSchema = dict[str, Any]
ToolPermissionMode = Literal["always_allow", "needs_approval"]
ElicitFieldType = Literal["string", "number", "integer", "boolean"]
ElicitationAction = Literal["accept", "decline", "cancel"]
ElicitFieldValue = str | float | bool | list[str]


class ElicitFieldSchema(TypedDict, total=False):
    """Flat JSON Schema property from an MCP elicitation form."""

    type: ElicitFieldType
    title: str
    description: str
    enum: list[str]
    minimum: float
    maximum: float
    default: ElicitFieldValue


class _OptionalRequestedSchema(TypedDict, total=False):
    required: list[str]


class ElicitationRequestedSchema(_OptionalRequestedSchema):
    """JSON Schema subset for fields to collect during elicitation."""

    type: Literal["object"]
    properties: dict[str, ElicitFieldSchema]


class _OptionalElicitationRequest(TypedDict, total=False):
    requestedSchema: ElicitationRequestedSchema


class ElicitationRequest(_OptionalElicitationRequest):
    """Mirrors MCP ``ElicitRequest.params`` (form mode)."""

    message: str


class _OptionalElicitationResult(TypedDict, total=False):
    content: dict[str, ElicitFieldValue]


class ElicitationResult(_OptionalElicitationResult):
    """Mirrors MCP ``ElicitResult``."""

    action: ElicitationAction


# Called when a remote tool requests user input mid-execution.
ElicitationCallback = (
    Callable[[str, ElicitationRequest], Awaitable[ElicitationResult]]
    | Callable[[str, ElicitationRequest, ElicitationMeta], Awaitable[ElicitationResult]]
)


@dataclass
class AgentInterrupt:
    """One user decision needed before the agent can continue."""

    id: str
    kind: Literal["approval", "elicitation"]
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    elicitation: ElicitationRequest | None = None


@dataclass(frozen=True)
class ApprovalDecision:
    tool_call_id: str
    approved: bool
    kind: Literal["approval"] = field(default="approval", init=False)


@dataclass(frozen=True)
class ElicitationDecision:
    tool_call_id: str
    result: ElicitationResult
    kind: Literal["elicitation"] = field(default="elicitation", init=False)


AgentInterruptDecision = ApprovalDecision | ElicitationDecision


class AgentInterruptedError(Exception):
    """The run needs user input. Completed siblings are retained for resume."""

    def __init__(
        self,
        interrupts: list[AgentInterrupt],
        completed_tool_results: dict[str, str] | None = None,
    ) -> None:
        if len(interrupts) == 1:
            interrupt = interrupts[0]
            message = f"Agent interrupted: {interrupt.kind} required for {interrupt.tool_name}"
        else:
            message = f"Agent interrupted: {len(interrupts)} user decisions required"
        super().__init__(message)
        self.interrupts = interrupts
        self.completed_tool_results = completed_tool_results


class ToolInterceptorCall(ApprovalMeta):
    tool_name: str
    args: dict[str, Any]


# A value replaces the result, an awaitable resolves to a value, and None delegates.
ToolInterceptor = Callable[[ToolInterceptorCall], object]

# Returns the end user's current access token, or None/"" to send none. Called before
# every remote tool request, including elicitation retries, so it can refresh the token.
GetAccessToken = Callable[[], str | None | Awaitable[str | None]]


class ToolActivityImage(TypedDict):
    mime_type: str
    data: str


class ToolActivityMedia(TypedDict):
    images: list[ToolActivityImage]


@dataclass
class AgentToolActivity:
    """A tool result that has been written to conversation memory."""

    tool_call_id: str
    tool_name: str
    input: Any
    output: Any
    denied: bool
    media: ToolActivityMedia | None = None
    type: Literal["tool-result"] = field(default="tool-result", init=False)


class OpenAITextContentPart(TypedDict):
    type: Literal["text"]
    text: str


class OpenAIImageURLPayload(TypedDict, total=False):
    url: str
    detail: str


class OpenAIImageURLContentPart(TypedDict):
    type: Literal["image_url"]
    image_url: OpenAIImageURLPayload


class OpenAIFilePayload(TypedDict, total=False):
    file_id: str
    file_data: str
    filename: str


class OpenAIFileContentPart(TypedDict):
    type: Literal["file"]
    file: OpenAIFilePayload


OpenAIInputContentPart = (
    OpenAITextContentPart | OpenAIImageURLContentPart | OpenAIFileContentPart
)
ChatMessageContent = str | list[OpenAIInputContentPart] | None


class AgentRunInputMessage(TypedDict):
    content: str | list[OpenAIInputContentPart]


AgentRunInput = str | list[OpenAIInputContentPart] | AgentRunInputMessage
