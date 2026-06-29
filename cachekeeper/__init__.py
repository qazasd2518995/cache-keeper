"""cache-keeper -- keep your LLM prompt prefix byte-stable so it stays cacheable.

Most LLM providers cache a request's longest matching *prefix*. Agent loops
silently lose that cache by mutating early context -- re-ordering tool schemas,
embedding a timestamp in the system prompt, serializing JSON with unsorted keys.
A single changed byte near the front invalidates the whole prefix.

cache-keeper gives you:
  * a prompt COMPILER that assembles messages into a byte-canonical, append-only
    prefix (deterministic tool serialization, volatile fields hoisted to the
    suffix), and reports the stable prefix boundary;
  * a LINTER (`cachelint`) that fails CI when a change breaks prefix stability;
  * a SAVINGS estimator that quantifies the cacheable prefix and the tokens a
    cache hit would avoid re-billing.

Public API:
    from cachekeeper import PromptCompiler, prefix_hash, lint_stability
"""
from .compiler import PromptCompiler, CompiledPrompt, canonical_tool_json
from .stability import prefix_hash, common_prefix_len, lint_stability, StabilityReport
from .savings import estimate_savings, Savings

__all__ = [
    "PromptCompiler",
    "CompiledPrompt",
    "canonical_tool_json",
    "prefix_hash",
    "common_prefix_len",
    "lint_stability",
    "StabilityReport",
    "estimate_savings",
    "Savings",
]
__version__ = "0.1.0"
