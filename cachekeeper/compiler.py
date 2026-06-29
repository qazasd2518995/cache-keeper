"""The prompt compiler: assemble a byte-canonical, append-only prefix.

Cache-friendly prompt assembly follows two rules:

  1. Everything STABLE goes in the prefix, in a fixed order, serialized
     deterministically. The system prompt, tool schemas, and few-shot examples
     belong here -- they don't change between calls in a session.

  2. Everything VOLATILE goes in the suffix, after the stable boundary. Per-call
     timestamps, request IDs, the user's new message, and freshly retrieved
     context belong here -- they change every call and must never sit inside the
     cached prefix.

The compiler enforces deterministic tool serialization (sorted keys, fixed
separators) so a tool schema dict that happens to iterate in a different order
still produces identical bytes. It returns the assembled messages plus the byte
offset where the stable prefix ends, so you can hash and monitor that boundary.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


def canonical_tool_json(tools: list[dict]) -> str:
    """Serialize tool schemas to canonical JSON: sorted keys, fixed separators.

    Two semantically identical tool lists produce byte-identical output here,
    regardless of dict insertion order -- which is exactly what prefix caching
    needs.
    """
    return json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# Field names commonly embedded in prompts that change every call. If any of
# these appear in the *stable* parts, the compiler flags them -- they belong in
# the suffix.
VOLATILE_HINTS = (
    "timestamp", "request_id", "requestid", "trace_id", "session_id",
    "current_time", "now(", "datetime", "uuid", "nonce", "random",
)


@dataclass
class CompiledPrompt:
    messages: list[dict]
    prefix_messages: list[dict]
    suffix_messages: list[dict]
    prefix_text: str           # the canonical bytes of the stable prefix
    warnings: list[str] = field(default_factory=list)

    @property
    def prefix_bytes(self) -> int:
        return len(self.prefix_text.encode("utf-8"))


class PromptCompiler:
    """Builds cache-friendly message lists from structured parts."""

    def __init__(self, *, system: str = "", tools: list[dict] | None = None,
                 few_shot: list[dict] | None = None) -> None:
        self.system = system
        self.tools = tools or []
        self.few_shot = few_shot or []  # list of {"role","content"} example turns

    def compile(self, *, history: list[dict] | None = None, query: str = "",
                volatile: dict | None = None) -> CompiledPrompt:
        """Assemble the final messages with a stable prefix and volatile suffix.

        ``history`` (prior turns) and ``query`` (the new user message) plus any
        ``volatile`` fields go in the suffix; everything else is the stable prefix.
        """
        warnings: list[str] = []

        # --- stable prefix ---------------------------------------------
        prefix_messages: list[dict] = []
        system_block = self.system
        if self.tools:
            # tools are rendered into the system message via canonical JSON so the
            # bytes are deterministic regardless of dict ordering
            system_block = f"{system_block}\n\nTOOLS:\n{canonical_tool_json(self.tools)}"
        if system_block:
            prefix_messages.append({"role": "system", "content": system_block})
        prefix_messages.extend(self.few_shot)

        # warn if a volatile-looking token is sitting in the stable prefix
        prefix_text = _messages_to_text(prefix_messages)
        for hint in VOLATILE_HINTS:
            if hint in prefix_text.lower():
                warnings.append(
                    f"volatile-looking token {hint!r} found in the stable prefix; "
                    "move it to the suffix to keep the prefix cacheable"
                )

        # --- volatile suffix -------------------------------------------
        suffix_messages: list[dict] = list(history or [])
        if volatile:
            # render volatile fields as a single user-visible block in the suffix
            vol_text = "\n".join(f"{k}: {v}" for k, v in volatile.items())
            suffix_messages.append({"role": "user", "content": vol_text})
        if query:
            suffix_messages.append({"role": "user", "content": query})

        return CompiledPrompt(
            messages=prefix_messages + suffix_messages,
            prefix_messages=prefix_messages,
            suffix_messages=suffix_messages,
            prefix_text=prefix_text,
            warnings=warnings,
        )


def _messages_to_text(messages: list[dict]) -> str:
    """Canonical text rendering of messages for hashing the prefix boundary."""
    return "\n".join(
        f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages
    )
