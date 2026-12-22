"""Debug logging and JSON schema helpers for custom tools."""

from __future__ import annotations

import inspect
import json
import logging
from types import UnionType
from typing import (
    Any,
    Awaitable,
    Callable,
    NamedTuple,
    Optional,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from agentblit.types import OpenAIInputContentPart

logger = logging.getLogger("agentblit")


class DebugLogger:
    """When enabled, logs LLM and tool activity."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        if enabled and not logger.handlers:
            h = logging.StreamHandler()
            h.setFormatter(
                logging.Formatter("[agentblit] %(levelname)s: %(message)s")
            )
            logger.addHandler(h)
            logger.setLevel(logging.DEBUG)

    def log(self, msg: str, *args: Any) -> None:
        if self.enabled:
            logger.debug(msg, *args)

    def log_llm_request(self, model: str, message_count: int, tool_count: int) -> None:
        self.log(
            "LLM request model=%s messages=%s tools=%s",
            model,
            message_count,
            tool_count,
        )

    def log_tool_calls(self, calls: list[dict[str, Any]]) -> None:
        self.log("Tool calls: %s", json.dumps(calls, default=str))

    def log_tool_result(self, tool_call_id: str, ok: bool, preview: str) -> None:
        self.log("Tool result id=%s ok=%s preview=%s", tool_call_id, ok, preview[:500])


def _python_type_to_json_schema(tp: Any) -> dict[str, Any]:
    """Map simple Python types to JSON Schema fragments."""
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}
    if tp is bool:
        return {"type": "boolean"}
    if tp is str:
        return {"type": "string"}
    if tp is type(None):
        return {"type": "null"}

    origin = get_origin(tp)
    args = get_args(tp)

    if origin is list:
        inner = args[0] if args else Any
        return {"type": "array", "items": _python_type_to_json_schema(inner)}
    if origin is dict:
        return {"type": "object", "additionalProperties": True}

    # Union / Optional
    if origin is Union or origin is UnionType:
        non_none = [a for a in args if a not in (type(None), None)]
        if len(non_none) == 1:
            return _python_type_to_json_schema(non_none[0])
        return {"type": "string"}

    return {"type": "string"}


def function_to_tool_schema(
    fn: Callable[..., Any],
    explicit_schema: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Build a minimal JSON Schema object for ``parameters`` (OpenAI function calling)
    from a Python function's signature and type hints.

    When ``explicit_schema`` is provided, it is returned unchanged.
    """
    if explicit_schema is not None:
        return explicit_schema
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        ann = hints.get(name, param.annotation)
        if ann is inspect.Parameter.empty:
            ann = str

        properties[name] = _python_type_to_json_schema(ann)
        if param.default is inspect.Parameter.empty:
            required.append(name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    return schema


def json_dumps_safe(obj: Any) -> str:
    return json.dumps(obj, default=str)


_Request = TypeVar("_Request")
_Meta = TypeVar("_Meta")
_Result = TypeVar("_Result")


def _with_callback_meta(
    callback: (
        Callable[[str, _Request], Awaitable[_Result]]
        | Callable[[str, _Request, _Meta], Awaitable[_Result]]
    ),
) -> Callable[[str, _Request, _Meta], Awaitable[_Result]]:
    """Adapt a legacy callback once, before any calls into user code."""
    try:
        parameters = inspect.signature(callback).parameters.values()
    except (TypeError, ValueError):
        parameters = ()
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in parameters) or (
        sum(param.kind in positional for param in parameters) >= 3
    ):
        return cast(Callable[[str, _Request, _Meta], Awaitable[_Result]], callback)

    legacy = cast(Callable[[str, _Request], Awaitable[_Result]], callback)

    def without_meta(tool_name: str, request: _Request, meta: _Meta) -> Awaitable[_Result]:
        return legacy(tool_name, request)

    return without_meta


def redact_tool_result_for_log(value: Any) -> Any:
    """Redact large base64 fields in a JSON tool result."""
    if isinstance(value, list):
        return [redact_tool_result_for_log(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                f"[base64 {len(item)} chars]"
                if key in {"data", "image_base64"} and isinstance(item, str) and len(item) > 200
                else redact_tool_result_for_log(item)
            )
            for key, item in value.items()
        }
    return value


def redact_chat_message_for_log(message: dict[str, Any]) -> dict[str, Any]:
    """Redact large data-URL images and serialized tool result fields."""
    content = message.get("content")
    if message.get("role") == "tool" and isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return message
        redacted = redact_tool_result_for_log(parsed)
        if redacted != parsed:
            return {**message, "content": json_dumps_safe(redacted)}
    if not isinstance(content, list):
        return message

    parts = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else None
            if isinstance(url, str) and url.startswith("data:") and len(url) >= 200:
                part = {
                    **part,
                    "image_url": {**image, "url": f"[data-url {len(url)} chars]"},
                }
        parts.append(part)
    return {**message, "content": parts}


class ParsedToolResultMedia(NamedTuple):
    tool_content: str
    image_message: list[OpenAIInputContentPart] | None


def parse_tool_result_media(result_json: str) -> ParsedToolResultMedia:
    """Split a tool result into string content and an optional vision message."""
    try:
        parsed = json.loads(result_json)
    except json.JSONDecodeError:
        return ParsedToolResultMedia(result_json, None)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("content"), list):
        return ParsedToolResultMedia(result_json, None)

    text_parts: list[str] = []
    image_parts: list[OpenAIInputContentPart] = []
    for block in parsed["content"]:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            text_parts.append(block["text"])
        if block.get("type") == "image" and isinstance(block.get("data"), str) and block["data"]:
            mime_type = block.get("mimeType")
            if not isinstance(mime_type, str) or not mime_type:
                mime_type = "image/jpeg"
            image_parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{block['data']}",
                    "detail": "high",
                },
            })

    if not image_parts:
        return ParsedToolResultMedia(result_json, None)
    summary = "\n".join(text_parts).strip() or "Screenshot attached."
    return ParsedToolResultMedia(
        json_dumps_safe({"ok": True, "text": summary, "image": True}),
        [{"type": "text", "text": summary}, *image_parts],
    )
