"""
Example: answer mid-tool elicitation requests, then wait for the full reply.

Environment variables: same as basic_agent.py (LLM_API_KEY, AGENTBLIT_*, etc.).
"""

from __future__ import annotations

import asyncio
import os
import sys

from agentblit import Agent
from agentblit.types import ElicitationRequest, ElicitationResult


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


async def elicitation_callback(
    tool_name: str, request: ElicitationRequest
) -> ElicitationResult:
    print(f"\n[{tool_name}] {request['message']}")
    schema = request.get("requestedSchema")
    content: dict[str, str] = {}
    if schema:
        for field_name, field in schema.get("properties", {}).items():
            label = field.get("title") or field_name
            answer = input(f"{label}: ").strip()
            content[field_name] = answer
        return {"action": "accept", "content": content}
    answer = input("Accept? [y/N]: ").strip().lower()
    if answer in ("y", "yes"):
        return {"action": "accept", "content": {}}
    return {"action": "decline"}


async def main() -> None:
    agent = Agent(
        api_key=_require_env("LLM_API_KEY"),
        agentblit_api_key=_require_env("AGENTBLIT_API_KEY"),
        agentblit_url=os.environ.get(
            "AGENTBLIT_URL", "https://console.agentblit.com"
        ),
        session_id=os.environ.get("AGENTBLIT_SESSION_ID") or None,
        elicitation_callback=elicitation_callback,
        debug=True,
    )
    prompt = os.environ.get(
        "AGENTBLIT_PROMPT",
        "Use tools if you need extra input from me.",
    )
    text = await agent.run_sync(prompt)
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
