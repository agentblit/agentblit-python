# AgentBlit Python SDK

Build LLM agents with:
- AgentBlit remote tools
- optional local Python tools
- streaming output
- approval-gated actions and tool elicitation with interrupt and resume
- token-budgeted memory with automatic summarization

## Install

```bash
cd agentblit-python
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## Quick Start

```python
import asyncio
from agentblit import Agent, tool

@tool(description="Add two integers.")
def add(a: int, b: int) -> int:
    return a + b

async def main() -> None:
    agent = Agent(
        api_key="YOUR_LLM_KEY",
        agentblit_api_key="YOUR_AGENTBLIT_KEY",
        custom_tools=[add],
    )

    async for chunk in agent.run("What is 200 + 30? Use tools if needed."):
        print(chunk, end="")
    print()

asyncio.run(main())
```

## Multimodal Input (OpenAI Content Parts)

`agent.run(...)` accepts:
- a plain string (existing behavior), or
- OpenAI-style content parts (`text`, `image_url`, `file`), or
- an object with a `content` field containing either of the above.

```python
input_parts = [
    {"type": "text", "text": "What is shown in this image?"},
    {
        "type": "image_url",
        "image_url": {"url": "https://example.com/sample.png", "detail": "auto"},
    },
]

async for chunk in agent.run(input_parts):
    # Output stream stays text chunks.
    print(chunk, end="")
print()
```

---

## 1) Agent Initialization Configs

`Agent(...)` accepts:

| Key | Type | Required | Default | Values / Format | Use Case |
|---|---|---|---|---|---|
| `api_key` | `str` | Yes | - | LLM provider API key | Send model requests |
| `agentblit_api_key` | `str` | Yes | - | AgentBlit API key (`X-API-Key`) | Load agent config + remote tools + analytics events |
| `agentblit_url` | `str` | No | `https://console.agentblit.com` | Valid base URL | Self-hosted or staging AgentBlit |
| `context_budget_tokens` | `int` | No | `100_000` | Integer `>= 1000` | Compact older conversation in place when the estimated token count exceeds this budget, excluding the system prompt |
| `max_tool_rounds` | `int` | No | `100` | Integer `>= 1` | Limit LLM-tool loop iterations |
| `debug` | `bool` | No | `False` | `True` or `False` | Enable verbose SDK logs |
| `model` | `str` | No | AgentBlit agent model | `vendor/model`, e.g. `openai/gpt-4o-mini` | Override the model loaded from AgentBlit |
| `session_id` | `str` | No | random UUID | Non-empty string | Reuse a session on tool calls and analytics events |
| `timeout` | `float` (seconds) | No | `30.0` | Positive number | Control HTTP timeout for LLM + AgentBlit |
| `approval_callback` | `ApprovalCallback` | No | stdin prompt | Async `(tool_name, args)` or `(tool_name, args, meta)` | Approve or deny `needs_approval` tools |
| `elicitation_callback` | `ElicitationCallback` | No | auto-cancel | Async `(tool_name, request)` or `(tool_name, request, meta)` | Answer mid-tool user-input requests from MCP or HTTP connectors |
| `custom_tools` | `list` | No | `[]` | Local `@tool` callables | Register app-specific local tools |
| `interrupt_on_user_input` | `bool` | No | `False` | `True` or `False` | Pause for approval and elicitation so the host can collect decisions and resume |
| `on_tool_activity` | `Callable[[AgentToolActivity], None]` | No | `None` | Sync function | Receive completed tool results as they are recorded |
| `tool_interceptor` | `ToolInterceptor` | No | `None` | Sync or async function | Supply a mock result before tool lookup and approval |
| `get_access_token` | `GetAccessToken` | No | `None` | Sync or async function returning `str` or `None` | Send the end user's access token to HTTP and code connectors on every tool call |

---

## 2) All SDK Features

- Vendor routing for `openai`, `anthropic`, `gemini`, and `openrouter`
- Remote AgentBlit agent config and tools (`GET /api/1.0/agent`, `POST /api/1.0/tools/call`)
- Local tools via `@tool`, `custom_tools`, and `agent.register_tool(...)`, with optional `input_schema`
- Approval-gated tools (`needs_approval`) with callback or terminal prompt
- Per-call end-user access tokens for HTTP and code connectors via `get_access_token`
- Mid-execution elicitation (`elicitation_required`) with retry until accept, decline, or cancel
- OpenAI-native multimodal inputs (`text`, `image_url`, `file`)
- Streaming text responses with `async for chunk in agent.run(...)`
- Non-streaming completion via `await agent.run_sync(...)`
- Multi-round tool calling in one `run()`
- In-place memory compaction using `context_budget_tokens`, with summaries folded into later compactions and tool rounds kept together
- Interrupts and resume for host-managed approval and elicitation, with completed siblings retained in memory
- Tool activity callbacks, mock tool results through an interceptor, and screenshot follow-ups for the model
- Default system guidance to use tools when they help answer accurately
- Automatic analytics batching (`agent_init`, `user_prompt`, `llm_call`, `tool_call`, `elicitation_request`, `elicitation_response`, `tools_updated`, `agent_loop_error`)
- Custom analytics via `agent.track(event_type, properties)`
- Optional `session_id` sent with `/api/1.0/tools/call` and analytics events

---

## 3) Examples

### Example 1: Basic Streaming Agent

```python
agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
)
```

Model, system prompt, agent id, and remote tools are loaded from AgentBlit on the first `run()`.

### Example 2: Approval-Gated Tool

```python
async def approval_callback(tool_name: str, args_dict: dict) -> bool:
    print("Approve tool call?", tool_name, args_dict)
    return tool_name != "delete_production_data"

agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
    approval_callback=approval_callback,
)
```

### Example 3: Elicitation and `run_sync`

Remote MCP or HTTP tools can pause and ask the host for user input. Return
`{"action": "cancel"}` if no UI is available. When `elicitation_callback` is
omitted, the SDK cancels those requests automatically.

```python
async def elicitation_callback(tool_name: str, request: dict) -> dict:
    print(tool_name, request["message"])
    return {"action": "accept", "content": {"city": "Berlin"}}

agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
    session_id="user-42",
    elicitation_callback=elicitation_callback,
)

text = await agent.run_sync("Look up the weather using tools.")
print(text)
```

### End-user access tokens

`get_access_token` runs before every remote tool request, including elicitation
retries, so you can refresh the token without creating a new `Agent`.

```python
async def get_access_token() -> str | None:
    return await auth.get_access_token()

agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
    get_access_token=get_access_token,
)
```

- The SDK sends `Authorization: Bearer <token>` to AgentBlit next to `X-API-Key`.
  `agentblit_api_key` is still required.
- AgentBlit forwards the token to every HTTP and code connector the agent calls,
  and never to MCP or native connectors. Only connect ones you trust with it.
- HTTP connectors receive it as `Authorization: Bearer <token>`. Code connector
  handlers read it as `ctx.accessToken`.
- HTTP connectors also still receive their stored key in `X-API-Key`. That header
  is deprecated for connector authentication.
- The token is not added to tool arguments, memory or analytics.
- Return `None` or `""` to call without a token. If the callback raises, the tool
  call fails with a generic error and is not sent. The SDK does not log the original
  error, because it may contain credentials. Handle or log it in your callback.
- Remote tool calls in the same round run concurrently, so the callback can be
  called concurrently. Share one in-flight refresh if your provider rotates
  refresh tokens. A sync callback blocks the event loop, so use an async one for
  network calls.

### Interrupt, collect decisions, and resume

Set `interrupt_on_user_input=True` to receive `AgentInterruptedError` whenever
the agent needs approval or elicitation. In this mode the host callbacks are
skipped. Use the interrupt's `tool_call_id` to construct each decision. A host
can serialize the interrupt with `dataclasses.asdict(interrupt)`.

```python
from agentblit import Agent, AgentInterruptedError, ApprovalDecision, ElicitationDecision

agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
    interrupt_on_user_input=True,
)

# ask_for_approval and collect_elicitation are your application's async UI handlers.
stream = agent.run("Look up the weather.")
while True:
    try:
        async for chunk in stream:
            print(chunk, end="")
        break
    except AgentInterruptedError as exc:
        decisions = []
        for interrupt in exc.interrupts:
            if interrupt.kind == "approval":
                approved = await ask_for_approval(interrupt.tool_name, interrupt.args)
                decisions.append(ApprovalDecision(interrupt.tool_call_id, approved))
            else:
                result = await collect_elicitation(interrupt.elicitation)
                decisions.append(ElicitationDecision(interrupt.tool_call_id, result))
        stream = agent.resume(decisions)
```

Use `agent.get_pending_tool_calls()` to inspect unresolved calls, or
`agent.close_dangling_tool_calls()` to record errors for abandoned calls.
Persist `agent.memory.messages` and restore with `agent.memory.replace(messages)`
to resume on another agent using the same `session_id`. If a restored pending
call was approved before it requested elicitation, include its earlier
`ApprovalDecision` alongside the new `ElicitationDecision`.

In callback mode, the optional third positional argument contains
`{"tool_call_id": ...}` for approval and
`{"tool_call_id": ..., "args": ...}` for elicitation.

### Tool activity and interception

`on_tool_activity` receives an `AgentToolActivity` after a tool result is
recorded, including a denial with `denied=True`. Its fields include
`tool_call_id`, `tool_name`, `input`, and `output`. For screenshot calls with
`share_with_user=True`, `media["images"]` contains dictionaries with
`mime_type` and base64 `data`. The model receives the latest screenshot after
the whole tool round completes, regardless of the sharing flag.

```python
def show_activity(activity):
    print(activity.tool_name, activity.output)

def mock_tool(call):
    if call["tool_name"] == "weather":
        return {"forecast": "sunny"}
    return None

agent = Agent(
    api_key="YOUR_LLM_KEY",
    agentblit_api_key="YOUR_AGENTBLIT_KEY",
    on_tool_activity=show_activity,
    tool_interceptor=mock_tool,
)
```

The interceptor receives `{"tool_call_id": ..., "tool_name": ..., "args": ...}`.
Return `None` to continue with normal tool execution. The SDK uses strings
verbatim and JSON-serializes other return values.

### Migrating from max_history

Remove `max_history` from `Agent` or `ChatMemory` and use
`context_budget_tokens` to set a custom budget. The default is 100,000
estimated tokens and the minimum is 1,000. Choose a budget for your model and
expected message sizes. Each compaction updates `memory.messages` with a summary
and recent messages, so save it after each run if you persist conversations.

## Repo Examples

- [`examples/basic_agent.py`](examples/basic_agent.py) - interactive terminal chat with remote tools.
- [`examples/custom_tools.py`](examples/custom_tools.py) - local `@tool` functions + AgentBlit tools.
- [`examples/multimodal_input.py`](examples/multimodal_input.py) - OpenAI-style multimodal input with text stream output.
- [`examples/elicitation.py`](examples/elicitation.py) - mid-tool elicitation callback and `run_sync`.

## Publishing (maintainers)

[`scripts/publish.sh`](scripts/publish.sh) tests, builds and uploads the
committed code to PyPI. It needs Python 3.10 or newer and a
[PyPI API token](https://pypi.org/manage/account/token/), which it asks for
before uploading.

First update the version in both `pyproject.toml` and `agentblit/__init__.py`,
and commit. A version can only be uploaded once. Then, from the repo root,
rehearse without uploading:

```bash
./scripts/publish.sh --dry-run
```

Publish:

```bash
./scripts/publish.sh
```

To choose an interpreter, set `PYTHON`, for example
`PYTHON=/opt/homebrew/bin/python3 ./scripts/publish.sh`.
