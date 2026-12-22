"""
Minimal example: interactive terminal chat with AgentBlit remote tools.

Environment variables:
  LLM_API_KEY          — LLM provider key (OpenAI, OpenRouter, etc.)  [required]
  AGENTBLIT_API_KEY    — X-API-Key for AgentBlit                      [required]
  AGENTBLIT_URL        — base URL (default https://console.agentblit.com)
  LLM_MODEL            — optional model id (default openai/gpt-4o-mini)
"""

from __future__ import annotations

import asyncio
import os
import sys

from agentblit import Agent

_QUIT = frozenset({"/q", "/quit", "/exit", "quit", "exit"})


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(
            f"Missing environment variable {name}.\n"
            f"  export {name}=your-key-here",
            file=sys.stderr,
        )
        sys.exit(1)
    return value


async def main() -> None:
    llm_key = _require_env("LLM_API_KEY")
    agentblit_key = _require_env("AGENTBLIT_API_KEY")

    agent = Agent(
        api_key=llm_key,
        agentblit_api_key=agentblit_key,
        debug=True,
        timeout=float(os.environ.get("AGENTBLIT_TIMEOUT", "30")),
    )

    print(
        "AgentBlit chat (history kept in-session). "
        "Send /quit or press Ctrl+D to exit.\n"
    )
    try:
        while True:
            try:
                line = await asyncio.to_thread(input, "You: ")
            except EOFError:
                print()
                break
            user_msg = line.strip()
            if not user_msg:
                continue
            if user_msg.lower() in _QUIT:
                break
            print("Assistant: ", end="", flush=True)
            async for chunk in agent.run(user_msg):
                print(chunk, end="", flush=True)
            print()
    except KeyboardInterrupt:
        print("\nInterrupted.")


if __name__ == "__main__":
    asyncio.run(main())
