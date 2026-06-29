"""Prefix-stability checking -- the heart of the linter.

A prompt prefix is "stable" across calls if its leading bytes are identical, so
the provider's prefix cache keeps hitting. These helpers measure how much of the
prefix two prompt builds share, and the linter turns that into a pass/fail signal
for CI: if a code change shrinks the stable prefix below a threshold, the build
fails before the regression ships and silently 10x's the bill.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


def prefix_hash(text: str, *, n_bytes: int | None = None) -> str:
    """SHA-256 of the prefix (optionally just the first ``n_bytes``)."""
    data = text.encode("utf-8")
    if n_bytes is not None:
        data = data[:n_bytes]
    return hashlib.sha256(data).hexdigest()


def common_prefix_len(a: str, b: str) -> int:
    """Number of leading bytes shared by two strings (UTF-8)."""
    ba, bb = a.encode("utf-8"), b.encode("utf-8")
    n = min(len(ba), len(bb))
    i = 0
    while i < n and ba[i] == bb[i]:
        i += 1
    return i


@dataclass
class StabilityReport:
    stable: bool
    shared_prefix_bytes: int
    baseline_prefix_bytes: int
    candidate_prefix_bytes: int
    stability_ratio: float          # shared / baseline
    first_divergence: int           # byte offset where they first differ (-1 if identical)
    divergence_excerpt: str         # text around the divergence point

    def explain(self) -> str:
        if self.stable:
            return (f"prefix STABLE: {self.shared_prefix_bytes} bytes shared "
                    f"({self.stability_ratio:.1%} of baseline)")
        return (f"prefix BROKEN at byte {self.first_divergence}: "
                f"only {self.stability_ratio:.1%} of the baseline prefix is still shared\n"
                f"  near: ...{self.divergence_excerpt}...")


def lint_stability(baseline_prefix: str, candidate_prefix: str,
                   *, min_ratio: float = 0.99) -> StabilityReport:
    """Compare two prefix builds; ``stable`` is True iff they share >= min_ratio.

    Use ``min_ratio=1.0`` to require byte-identical prefixes (the strictest, and
    the right default for a tool/system block that should never change), or a
    slightly lower ratio to tolerate a small trailing difference.
    """
    shared = common_prefix_len(baseline_prefix, candidate_prefix)
    base_len = len(baseline_prefix.encode("utf-8"))
    cand_len = len(candidate_prefix.encode("utf-8"))
    ratio = shared / base_len if base_len else 1.0
    identical = baseline_prefix == candidate_prefix
    first_div = -1 if identical else shared

    excerpt = ""
    if not identical:
        ba = baseline_prefix.encode("utf-8")
        lo = max(0, shared - 20)
        excerpt = ba[lo:shared + 20].decode("utf-8", errors="replace")

    return StabilityReport(
        stable=ratio >= min_ratio,
        shared_prefix_bytes=shared,
        baseline_prefix_bytes=base_len,
        candidate_prefix_bytes=cand_len,
        stability_ratio=ratio,
        first_divergence=first_div,
        divergence_excerpt=excerpt,
    )
