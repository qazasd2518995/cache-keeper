"""Estimate the cost a stable, cacheable prefix saves.

Providers that cache prompt prefixes bill cached input tokens at a discount
(commonly 25-50% of the normal input rate). The savings of a stable prefix, per
cached call, is:

    saved = prefix_tokens * input_rate * (1 - cache_rate_multiplier)

This module computes that estimate from the prefix size. It can also use a
provider's reported ``cached_tokens`` when available (some APIs expose it in the
usage object); when they don't, the estimate is clearly labelled as such rather
than pretending to measure a cache hit that can't be observed.
"""
from __future__ import annotations

from dataclasses import dataclass


# rough token estimate: ~4 bytes/token for English text
def estimate_tokens(text: str) -> int:
    return max(1, len(text.encode("utf-8")) // 4)


@dataclass
class Savings:
    prefix_tokens: int
    calls: int
    input_rate_per_mtok: float       # USD per 1M input tokens
    cache_multiplier: float          # cached tokens billed at this fraction of input_rate
    measured: bool                   # True if from provider cached_tokens, else estimated

    @property
    def saved_per_call_usd(self) -> float:
        full = self.prefix_tokens * self.input_rate_per_mtok / 1_000_000
        return full * (1 - self.cache_multiplier)

    @property
    def saved_total_usd(self) -> float:
        # first call populates the cache (no saving); the rest hit it
        cached_calls = max(0, self.calls - 1)
        return self.saved_per_call_usd * cached_calls

    def explain(self) -> str:
        label = "measured" if self.measured else "estimated (provider cache hit not directly observable)"
        return (
            f"stable prefix: ~{self.prefix_tokens} tokens\n"
            f"calls: {self.calls} (first populates cache, {max(0, self.calls-1)} hit it)\n"
            f"input rate: ${self.input_rate_per_mtok}/Mtok, cached at {self.cache_multiplier:.0%}\n"
            f"saved per cached call: ${self.saved_per_call_usd:.6f}\n"
            f"saved total: ${self.saved_total_usd:.4f}  ({label})"
        )


def estimate_savings(prefix_text: str, *, calls: int = 100,
                     input_rate_per_mtok: float = 0.15,
                     cache_multiplier: float = 0.5,
                     cached_tokens: int | None = None) -> Savings:
    """Estimate dollars saved by keeping ``prefix_text`` cacheable across ``calls``.

    If ``cached_tokens`` (from a provider usage object) is given, use it as the
    measured prefix size and mark the result as measured.
    """
    if cached_tokens is not None:
        return Savings(prefix_tokens=cached_tokens, calls=calls,
                       input_rate_per_mtok=input_rate_per_mtok,
                       cache_multiplier=cache_multiplier, measured=True)
    return Savings(prefix_tokens=estimate_tokens(prefix_text), calls=calls,
                   input_rate_per_mtok=input_rate_per_mtok,
                   cache_multiplier=cache_multiplier, measured=False)
