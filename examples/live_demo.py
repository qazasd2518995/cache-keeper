"""Live demo: a stable prefix keeps the prompt's leading bytes identical across
calls, which is the precondition for a provider's prefix cache to hit.

This sends two requests that share a compiled stable prefix but differ in the
suffix (the user query), and prints the prefix hash and token usage for each.
The prefix hash is identical across calls -- that is the property prefix caching
depends on. (Whether a given provider/plan reports a cache hit in its usage
object varies; cache-keeper's value is guaranteeing the precondition and gating
it in CI, independent of any one provider's telemetry.)

Requires GROQ_API_KEY.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

from cachekeeper import PromptCompiler, prefix_hash, estimate_savings  # noqa: E402

MODEL = "openai/gpt-oss-120b"


def call(messages: list[dict]) -> dict:
    key = os.environ["GROQ_API_KEY"]
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": MODEL, "messages": messages, "max_tokens": 20},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    compiler = PromptCompiler(
        system="You are a coding agent. Be precise. " * 40,  # a big stable system block
        tools=[{"name": "read_file", "description": "read a file"},
               {"name": "write_file", "description": "write a file"}],
    )

    for q in ["What is 2+2?", "Name a sorting algorithm."]:
        compiled = compiler.compile(query=q)
        print(f"query: {q!r}")
        print(f"  stable prefix hash: {prefix_hash(compiled.prefix_text)[:16]}  "
              f"({compiled.prefix_bytes} bytes)")
        data = call(compiled.messages)
        usage = data.get("usage", {})
        print(f"  prompt_tokens: {usage.get('prompt_tokens')}  "
              f"completion_tokens: {usage.get('completion_tokens')}")

    s = estimate_savings(compiler.compile(query="x").prefix_text, calls=1000)
    print()
    print(s.explain())


if __name__ == "__main__":
    main()
