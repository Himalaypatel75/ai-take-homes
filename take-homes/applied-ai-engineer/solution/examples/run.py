"""Runner for the worked examples.

Each example prints what it is, why it is in the suite, what a correct system
does, and then the response it actually produced. Every example asserts its
own expectation, so this doubles as a smoke test: a non-zero exit means one of
them stopped behaving.
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from .catalog import BY_NAME, EXAMPLES, _wrap

RULE = "═" * 78
THIN = "─" * 78


def _print_example(ex, index: int, total: int) -> bool:
    print(f"\n{RULE}")
    print(f"[{index}/{total}] {ex.name}  ·  {'model (replayed)' if ex.needs_model else 'deterministic'}")
    print(f"{ex.title}")
    print(RULE)
    print("\nWHAT THIS IS")
    print(_wrap(ex.description))
    print("\nWHY IT MATTERS")
    print(_wrap(ex.why_it_matters))
    print("\nEXPECTED")
    print(_wrap(ex.expectation))

    try:
        result = ex.run()
    except Exception as exc:  # noqa: BLE001 - a broken example is a failure, not a crash
        print(f"\nRESPONSE\n  EXAMPLE ERRORED: {type(exc).__name__}: {exc}")
        print(f"\n  → FAIL")
        return False

    print("\nOUTCOME")
    print(_wrap(result.outcome))
    print(f"\nRESPONSE\n{THIN}")
    print(textwrap.indent(result.response.rstrip(), "  "))
    print(THIN)
    if result.notes:
        print("\nNOTES")
        for n in result.notes:
            print(_wrap(f"• {n}"))
    print(f"\n  → {'PASS' if result.passed else 'FAIL'}")
    return result.passed


def main(args: argparse.Namespace) -> int:
    if getattr(args, "list", False):
        print(f"\n{len(EXAMPLES)} examples\n")
        for e in EXAMPLES:
            tag = "model " if e.needs_model else "offline"
            print(f"  [{tag}] {e.name}")
            print(f"           {e.title}")
            print(f"           {textwrap.shorten(e.description, 92)}\n")
        print("Run one:  python -m bark examples --name <name>")
        print("Offline only:  python -m bark examples --offline")
        return 0

    if name := getattr(args, "name", None):
        if name not in BY_NAME:
            print(f"unknown example {name!r}. Try --list.", file=sys.stderr)
            return 2
        selected = [BY_NAME[name]]
    else:
        selected = [e for e in EXAMPLES if not (args.offline and e.needs_model)]

    results = [_print_example(e, i + 1, len(selected)) for i, e in enumerate(selected)]

    passed = sum(results)
    print(f"\n{RULE}")
    print(f"{passed}/{len(results)} examples behaved as documented.")
    if passed != len(results):
        failed = [e.name for e, ok in zip(selected, results) if not ok]
        print(f"FAILED: {', '.join(failed)}")
    print(RULE)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--list", action="store_true")
    p.add_argument("--offline", action="store_true")
    sys.exit(main(p.parse_args()))
