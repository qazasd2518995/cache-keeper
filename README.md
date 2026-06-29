# cache-keeper

[![CI](https://github.com/qazasd2518995/cache-keeper/actions/workflows/ci.yml/badge.svg)](https://github.com/qazasd2518995/cache-keeper/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Keep your LLM prompt prefix byte-stable so it stays cacheable. Most providers
cache a request's longest matching prefix and bill cached tokens at a discount.
Agent loops silently lose that cache by mutating early context — re-ordering tool
schemas, embedding a timestamp in the system prompt, serializing JSON with
unsorted keys. A single changed byte near the front invalidates the whole prefix
and quietly multiplies the bill.

cache-keeper is three small, dependency-free pieces:

- a **prompt compiler** that assembles messages into a byte-canonical,
  append-only prefix, with volatile fields hoisted out to the suffix;
- a **linter** (`cachelint`) that fails CI when a change breaks prefix stability;
- a **savings estimator** that quantifies what a stable prefix is worth.

## The problem, concretely

```python
# Looks harmless. Silently uncacheable: the timestamp sits in the prefix,
# so every call has a different leading byte sequence and never cache-hits.
system = f"You are an agent. The time is {now()}."
```

```python
# Also uncacheable: dict order isn't guaranteed, so the serialized tool block
# can differ byte-for-byte between runs even though the tools are identical.
messages = [{"role": "system", "content": system + json.dumps(tools)}]
```

cache-keeper makes the stable/volatile split explicit and enforces it.

## Compiler

```python
from cachekeeper import PromptCompiler

compiler = PromptCompiler(
    system="You are a coding agent.",
    tools=[{"name": "read_file", "description": "read a file"}],
)

compiled = compiler.compile(
    query="add a docstring to parse()",
    volatile={"timestamp": "2026-06-29T14:32:00Z", "request_id": "abc123"},
)

compiled.prefix_text     # byte-canonical stable prefix (system + tools + few-shot)
compiled.messages        # full message list, ready to send
compiled.warnings        # e.g. "volatile token 'timestamp' found in the prefix"
```

- Tool schemas are serialized with **sorted keys and fixed separators**, so two
  semantically identical tool lists produce identical bytes regardless of dict
  order.
- The **query, history, and volatile fields go in the suffix**, after the stable
  boundary — never inside the cached prefix.
- If a volatile-looking token (timestamp, request_id, uuid, …) is detected in the
  stable prefix, the compiler **warns**.

## Linter (CI gate)

Capture your prefix once as a golden file, then fail the build when a change
diverges from it:

```bash
cachelint compile examples/agent_spec.json --out current_prefix.txt
cachelint lint examples/golden_prefix.txt current_prefix.txt --min-ratio 1.0
```

```
prefix BROKEN at byte 101: only 21.2% of the baseline prefix is still shared
  near: ...the available tools.\n\nTOOLS:\n[{"descript...
```

Exit code is `1` when the prefix is broken below the threshold — drop it into CI
so a change that would silently reduce cache hits fails review.

The included GitHub Actions workflow shows this as a `prefix-gate` job.

## Savings estimator

```bash
cachelint savings prefix.txt --calls 1000 --rate 0.15
```

```
stable prefix: ~391 tokens
calls: 1000 (first populates cache, 999 hit it)
input rate: $0.15/Mtok, cached at 50%
saved per cached call: $0.000029
saved total: $0.0293  (estimated)
```

The estimate is computed from the cacheable prefix size and the provider's cache
discount. If a provider reports `cached_tokens` in its usage object, pass it in
and the result is marked **measured**; otherwise it is clearly labelled
**estimated**, rather than pretending to observe a cache hit that the API doesn't
expose.

## Live demo

```bash
pip install -e ".[demo]"
GROQ_API_KEY=... python examples/live_demo.py
```

Two requests with different queries but a shared compiled prefix print the same
prefix hash — the precondition a prefix cache needs:

```
query: 'What is 2+2?'
  stable prefix hash: 7afa6440b333253d  (1567 bytes)
query: 'Name a sorting algorithm.'
  stable prefix hash: 7afa6440b333253d  (1567 bytes)
```

## Why provider-agnostic

cache-keeper guarantees the *precondition* for prefix caching — a byte-stable
prefix — and gates it in CI. That value holds regardless of whether a given
provider or plan surfaces cache-hit telemetry, which many don't. The compiler and
linter are pure, deterministic, and fully tested offline.

## Installation

```bash
git clone https://github.com/qazasd2518995/cache-keeper.git
cd cache-keeper

python -m venv venv && source venv/bin/activate
pip install -e .
```

The core has no third-party dependencies; `requests` is only needed for the live
demo (`pip install -e ".[demo]"`).

## Testing

```bash
pip install -e . pytest
pytest -q     # 15 tests, fully offline
```

Tests cover determinism (order-independent tool serialization), the
prefix/suffix split, volatile-token detection, the linter's stable/broken
verdicts and tolerance threshold, and the savings math.

## Project layout

```
cachekeeper/
  compiler.py    assemble a byte-canonical stable prefix + volatile suffix
  stability.py   prefix hashing, common-prefix length, the lint verdict
  savings.py     estimate (or measure) the cost a cacheable prefix saves
  cli.py         compile / lint / savings
tests/           offline tests
examples/        a prompt spec, a golden prefix, and a live Groq demo
```

## License

MIT
