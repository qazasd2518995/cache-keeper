"""cache-keeper command-line interface.

    # lint prefix stability between two captured prefixes (CI gate)
    cachelint lint baseline_prefix.txt candidate_prefix.txt --min-ratio 1.0

    # estimate the savings a stable prefix buys over N calls
    cachelint savings prefix.txt --calls 1000 --rate 0.15

    # compile a prompt spec to a prefix and show its hash + warnings
    cachelint compile spec.json

The `lint` command exits 1 when the prefix is broken below the threshold, so it
gates CI. `spec.json` is {"system": "...", "tools": [...], "few_shot": [...]}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .compiler import PromptCompiler
from .savings import estimate_savings
from .stability import lint_stability, prefix_hash


def cmd_lint(args: argparse.Namespace) -> int:
    baseline = Path(args.baseline).read_text(encoding="utf-8")
    candidate = Path(args.candidate).read_text(encoding="utf-8")
    report = lint_stability(baseline, candidate, min_ratio=args.min_ratio)
    print(report.explain())
    print(f"baseline hash: {prefix_hash(baseline)[:16]}")
    print(f"candidate hash: {prefix_hash(candidate)[:16]}")
    if not report.stable:
        print("\nPrefix stability broken: this change will reduce prompt-cache hits.", file=sys.stderr)
        return 1
    return 0


def cmd_savings(args: argparse.Namespace) -> int:
    prefix = Path(args.prefix).read_text(encoding="utf-8")
    s = estimate_savings(prefix, calls=args.calls, input_rate_per_mtok=args.rate,
                         cache_multiplier=args.cache_multiplier)
    print(s.explain())
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    compiler = PromptCompiler(
        system=spec.get("system", ""),
        tools=spec.get("tools", []),
        few_shot=spec.get("few_shot", []),
    )
    compiled = compiler.compile(query=spec.get("query", ""))
    print(f"stable prefix: {compiled.prefix_bytes} bytes")
    print(f"prefix hash: {prefix_hash(compiled.prefix_text)[:16]}")
    if compiled.warnings:
        print("\nwarnings:")
        for w in compiled.warnings:
            print(f"  - {w}")
    if args.out:
        Path(args.out).write_text(compiled.prefix_text, encoding="utf-8")
        print(f"\nprefix written to {args.out}")
    return 1 if compiled.warnings and args.strict else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cachelint",
                                description="Keep your LLM prompt prefix byte-stable and cacheable.")
    p.add_argument("--version", action="version", version=f"cache-keeper {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pl = sub.add_parser("lint", help="check prefix stability between two prefixes (CI gate)")
    pl.add_argument("baseline")
    pl.add_argument("candidate")
    pl.add_argument("--min-ratio", type=float, default=1.0, help="required shared-prefix fraction")
    pl.set_defaults(func=cmd_lint)

    psv = sub.add_parser("savings", help="estimate dollars saved by a cacheable prefix")
    psv.add_argument("prefix")
    psv.add_argument("--calls", type=int, default=100)
    psv.add_argument("--rate", type=float, default=0.15, help="USD per 1M input tokens")
    psv.add_argument("--cache-multiplier", type=float, default=0.5)
    psv.set_defaults(func=cmd_savings)

    pc = sub.add_parser("compile", help="compile a prompt spec to a stable prefix")
    pc.add_argument("spec", help="path to a JSON spec {system, tools, few_shot, query}")
    pc.add_argument("--out", help="write the compiled prefix here")
    pc.add_argument("--strict", action="store_true", help="exit 1 on any volatile-token warning")
    pc.set_defaults(func=cmd_compile)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
