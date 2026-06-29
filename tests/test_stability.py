"""Stability linter + savings tests."""
from cachekeeper.stability import common_prefix_len, lint_stability, prefix_hash
from cachekeeper.savings import estimate_savings, estimate_tokens


def test_common_prefix_len():
    assert common_prefix_len("hello world", "hello there") == len("hello ")
    assert common_prefix_len("abc", "abc") == 3
    assert common_prefix_len("", "abc") == 0


def test_identical_prefix_is_stable():
    text = "SYSTEM: you are helpful\nTOOLS: [...]"
    report = lint_stability(text, text, min_ratio=1.0)
    assert report.stable
    assert report.stability_ratio == 1.0
    assert report.first_divergence == -1


def test_broken_prefix_is_detected():
    base = "SYSTEM: you are helpful. timestamp=AAAA. rest of prompt..."
    # a change near the FRONT (the timestamp) breaks the whole downstream prefix
    cand = "SYSTEM: you are helpful. timestamp=BBBB. rest of prompt..."
    report = lint_stability(base, cand, min_ratio=1.0)
    assert not report.stable
    assert report.first_divergence > 0
    assert report.stability_ratio < 1.0


def test_min_ratio_tolerance():
    base = "stable_part_" * 10 + "tail_changes"
    cand = "stable_part_" * 10 + "tail_DIFFERENT"
    # most of the prefix is shared; a lenient ratio passes, a strict one fails
    assert lint_stability(base, cand, min_ratio=0.8).stable
    assert not lint_stability(base, cand, min_ratio=1.0).stable


def test_prefix_hash_changes_with_content():
    assert prefix_hash("abc") != prefix_hash("abd")
    assert prefix_hash("abc") == prefix_hash("abc")


def test_savings_first_call_populates_cache():
    s = estimate_savings("x" * 4000, calls=1, input_rate_per_mtok=0.15)
    # a single call can't hit the cache it just populated
    assert s.saved_total_usd == 0.0


def test_savings_scale_with_calls():
    s10 = estimate_savings("x" * 4000, calls=10)
    s100 = estimate_savings("x" * 4000, calls=100)
    assert s100.saved_total_usd > s10.saved_total_usd
    assert not s100.measured  # estimated, not measured


def test_measured_savings_uses_cached_tokens():
    s = estimate_savings("ignored", calls=50, cached_tokens=1200)
    assert s.measured
    assert s.prefix_tokens == 1200


def test_estimate_tokens_roughly_four_bytes_each():
    assert estimate_tokens("a" * 400) == 100
