"""
Example: register local Python functions as tools alongside AgentBlit tools.

Environment variables: same as basic_agent.py (LLM_API_KEY, AGENTBLIT_*, etc.).
"""

from __future__ import annotations

import asyncio
import os
import sys

from agentblit import Agent, tool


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


@tool(description="Return a friendly greeting for a name.")
def greet(name: str) -> str:
    return f"Hello, {name}!"


@tool(
    name="double",
    description="Double an integer.",
    permission_mode="always_allow",
)
def double_value(x: int) -> int:
    return x * 2


async def main() -> None:
    llm_key = _require_env("LLM_API_KEY")
    agentblit_key = _require_env("AGENTBLIT_API_KEY")

    agent = Agent(
        api_key=llm_key,
        agentblit_url=os.environ.get(
            "AGENTBLIT_URL", "https://console.agentblit.com"
        ),
        agentblit_api_key=agentblit_key,
        debug=True,
        custom_tools=[greet, double_value],
    )

    # Or register after construction:
    # agent.register_tool(greet)

    prompt = os.environ.get(
        "AGENTBLIT_PROMPT",
        "Use the greet tool for the name Ada, then double 21 with double.",
    )
    async for chunk in agent.run(prompt):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
