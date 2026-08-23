"""Command line entry point.

    python -m bark run [--only call-001,call-002] [--record] [--provider ...]
    python -m bark review [--verbose] [--html]
    python -m bark approve <id>... | --auto
    python -m bark reject <id>... --reason "..."
    python -m bark publish [--dry-run]
    python -m bark health
    python -m bark eval [--repeat N]
    python -m bark examples [--name ...] [--list]
    python -m bark reset [--yes]
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from .config import PIPELINE_VERSION, SETTINGS, Settings
from .llm import build_client, resolve_provider_name
from .store import Store, read_jsonl
from .trace import Tracer, new_run_id


def _settings_from_args(args: argparse.Namespace) -> Settings:
    s = SETTINGS
    if getattr(args, "provider", None):
        s.provider = args.provider
    if getattr(args, "model", None):
        s.model = args.model
    if getattr(args, "concurrency", None):
        s.concurrency = args.concurrency
    s.ensure_dirs()
    return s


def _only_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import run

    settings = _settings_from_args(args)
    run_id = new_run_id()
    tracer = Tracer(settings, run_id=run_id, stream_to_stderr=args.verbose)
    llm = build_client(settings, provider=settings.provider, record=args.record,
                       replay=args.replay, tracer=tracer)
    store = Store(settings)

    print(f"bark {PIPELINE_VERSION} · run {run_id}")
    print(f"provider={llm.provider.name} model={settings.model} "
          f"concurrency={settings.concurrency}"
          + (" [recording cassettes]" if args.record else "")
          + (" [replay only]" if args.replay else ""))

    result = run(settings, llm, only=_only_list(args.only), tracer=tracer, store=store)
    s = result.summary

    print()
    print(f"  transcripts   {s['transcripts_processed']} processed, "
          f"{s['transcripts_failed']} failed, {s['transcripts_seen']} seen")
    print(f"  candidates    {s['candidates_total']} proposed by the model")
    print(f"  decisions     {s['action_file_new']} new · {s['action_corroborate']} corroborate · "
          f"{s['action_enablement']} enablement · {s['action_quarantine']} quarantined · "
          f"{s['action_none']} rejected")
    print(f"  model         {s['llm_calls']} live calls, {s['cassette_hits']} from cassette")
    print(f"  trace         {tracer.path}")

    if result.failures:
        print(f"\n  {len(result.failures)} transcript(s) failed and were isolated:")
        for f in result.failures[:8]:
            print(f"    {f['call_id']} [{f['stage']}] {f['error'][:110]}")
    if result.candidate_failures:
        print(f"\n  {len(result.candidate_failures)} candidate(s) failed inside otherwise-good calls:")
        for f in result.candidate_failures[:8]:
            print(f"    {f['call_id']} {f['title'][:50]} — {f['error'][:80]}")

    if result.alarms:
        print()
        for a in result.alarms:
            print(f"  [{a.level}] {a.metric}: {a.message}")

    pending = len([d for d in store.decisions.values() if d.get("review_status") == "pending"])
    print(f"\n{pending} item(s) awaiting review. Nothing has been written.")
    print("Next: python -m bark review")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from . import review as review_mod

    settings = _settings_from_args(args)
    store = Store(settings)
    items = review_mod.pending(store)

    if args.html:
        path = review_mod.render_html(items, Path(settings.state_dir) / "review.html")
        print(f"Wrote {path}")
        return 0

    if args.json:
        print(json.dumps(items, indent=2, default=str))
        return 0

    sys.stdout.write(review_mod.render_text(items, verbose=args.verbose))
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    from . import review as review_mod

    settings = _settings_from_args(args)
    store = Store(settings)
    who = args.who or getpass.getuser()
    changed = review_mod.approve(store, args.ids, who=who, auto=args.auto)
    print(f"Approved {len(changed)} item(s) as {who}." if changed else "Nothing to approve.")
    for c in changed:
        print(f"  {c}")
    if changed:
        print("\nNext: python -m bark publish")
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    from . import review as review_mod

    settings = _settings_from_args(args)
    store = Store(settings)
    who = args.who or getpass.getuser()
    changed = review_mod.reject(store, args.ids, who=who, reason=args.reason)
    print(f"Rejected {len(changed)} item(s) as {who}: {args.reason}")
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    from .publish import publish

    settings = _settings_from_args(args)
    tracer = Tracer(settings, run_id=new_run_id(), stream_to_stderr=args.verbose)
    store = Store(settings)
    stats = publish(store, settings, tracer=tracer, dry_run=args.dry_run)

    if stats["reconciled"]:
        print("Crash recovery:")
        for line in stats["reconciled"]:
            print(f"  {line}")
    print(f"{stats['approved_seen']} approved item(s) processed"
          + (" [DRY RUN — nothing written]" if args.dry_run else ""))
    print(f"  jira   {stats['jira_written']} written, {stats['jira_skipped']} already present")
    print(f"  slack  {stats['slack_written']} written, {stats['slack_skipped']} already present")
    if stats["errors"]:
        print(f"  errors {stats['errors']} (see {tracer.path})")
        return 1
    return 0


def cmd_health(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    runs = list(read_jsonl(Path(settings.logs_dir) / "runs.jsonl"))
    if not runs:
        print("No runs recorded yet.")
        return 0

    print(f"{len(runs)} run(s) recorded. Most recent first:\n")
    for r in reversed(runs[-args.limit:]):
        rates = r.get("rates", {})
        alarms = r.get("alarms", [])
        marker = "!!" if any(a["level"] == "ALARM" for a in alarms) else (" !" if alarms else "  ")
        print(f"{marker} {r['run_id']}  {r.get('finished_at', '')[:19]}")
        print(f"     {r.get('transcripts_processed', 0)} calls · "
              f"{r.get('action_file_new', 0)} new · {r.get('action_corroborate', 0)} corroborate · "
              f"{r.get('transcripts_failed', 0)} failed")
        print(f"     new/call {rates.get('file_new_per_call', 0):.3f} · "
              f"candidates/call {rates.get('candidates_per_call', 0):.2f} · "
              f"evidence drops {rates.get('evidence_drop_rate', 0):.1%} · "
              f"errors {rates.get('error_rate', 0):.1%}")
        for a in alarms:
            print(f"     [{a['level']}] {a['message']}")
        print()

    latest = runs[-1]
    bad = [a for a in latest.get("alarms", []) if a["level"] == "ALARM"]
    if bad:
        print(f"Latest run raised {len(bad)} alarm(s).")
        return 2
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from eval.harness import main as eval_main
    return eval_main(args)


def cmd_examples(args: argparse.Namespace) -> int:
    from examples.run import main as examples_main
    return examples_main(args)


def cmd_reset(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    targets = [
        Path(settings.state_dir),
        Path(settings.logs_dir),
        Path(settings.transcripts_dir).parent / "stubs" / "outbox",
    ]
    if not args.yes:
        print("This deletes local pipeline state and stub outbox contents:")
        for t in targets:
            print(f"  {t}")
        print("\nCassettes are preserved. Re-run with --yes to confirm.")
        return 1
    import shutil
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
    print("State cleared.")
    return 0


# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bark", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verbose", "-v", action="store_true", help="stream trace events to stderr")
    sub = p.add_subparsers(dest="command", required=True)

    def add_model_flags(sp):
        sp.add_argument("--provider", choices=["auto", "anthropic", "claude_cli", "replay", "off"])
        sp.add_argument("--model")
        sp.add_argument("--concurrency", type=int)

    r = sub.add_parser("run", help="read transcripts and build the review queue")
    r.add_argument("--only", help="comma-separated call ids, e.g. call-001,call-005")
    r.add_argument("--record", action="store_true", help="record model responses as cassettes")
    r.add_argument("--replay", action="store_true", help="cassettes only; fail on a miss")
    add_model_flags(r)
    r.set_defaults(func=cmd_run)

    v = sub.add_parser("review", help="show what is waiting for a human")
    v.add_argument("--html", action="store_true", help="write an HTML review console")
    v.add_argument("--json", action="store_true", help="raw queue as JSON")
    v.set_defaults(func=cmd_review)

    a = sub.add_parser("approve", help="approve one or more queued decisions")
    a.add_argument("ids", nargs="*")
    a.add_argument("--auto", action="store_true", help="approve every item marked low-risk")
    a.add_argument("--who", help="reviewer name (defaults to $USER)")
    a.set_defaults(func=cmd_approve)

    j = sub.add_parser("reject", help="reject one or more queued decisions")
    j.add_argument("ids", nargs="+")
    j.add_argument("--reason", required=True)
    j.add_argument("--who")
    j.set_defaults(func=cmd_reject)

    b = sub.add_parser("publish", help="write approved decisions to the Jira/Slack stubs")
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(func=cmd_publish)

    h = sub.add_parser("health", help="run history, rates and drift alarms")
    h.add_argument("--limit", type=int, default=8)
    h.set_defaults(func=cmd_health)

    e = sub.add_parser("eval", help="score against the labelled dev set")
    e.add_argument("--repeat", type=int, default=1, help="run N times and report per-case pass rate")
    e.add_argument("--json", action="store_true")
    e.add_argument("--fresh", action="store_true", help="ignore the extraction cache")
    e.add_argument("--record", action="store_true", help="record model responses as cassettes")
    e.add_argument("--replay", action="store_true", help="cassettes only; fail on a miss")
    add_model_flags(e)
    e.set_defaults(func=cmd_eval)

    x = sub.add_parser("examples", help="documented worked examples with their output")
    x.add_argument("--name", help="run one example by name")
    x.add_argument("--list", action="store_true", help="list example names and descriptions")
    x.add_argument("--offline", action="store_true", help="only examples that need no model")
    add_model_flags(x)
    x.set_defaults(func=cmd_examples)

    z = sub.add_parser("reset", help="clear local state, logs and outbox")
    z.add_argument("--yes", action="store_true")
    z.set_defaults(func=cmd_reset)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for attr in ("provider", "model", "concurrency", "record", "replay", "html",
                 "json", "verbose", "only", "auto", "who", "dry_run", "yes"):
        if not hasattr(args, attr):
            setattr(args, attr, None)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
