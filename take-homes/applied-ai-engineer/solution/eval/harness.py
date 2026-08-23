"""The eval.

Two layers, reported together:

  GOLDEN ASSERTIONS (the gate). 22 specific claims derived from
  `data/dev_labels.json`, each one something a second engineer would agree
  with by reading the labels. See eval/golden.py.

  AGGREGATE METRICS (the trend). Greedy alignment of predicted actionable
  decisions against labelled ones, giving precision / recall / F1 plus a
  false-positive count — "how much garbage would a reviewer wade through".
  The alignment is printed so nobody has to trust it.

STABILITY. `--repeat N` runs the whole thing N times with the extraction cache
disabled, so each pass is an independent sample of a non-deterministic model.
The output is a per-assertion PASS RATE, not a pass/fail. This matters more
than the single-run number: an assertion at 3/5 is a broken assertion or a
broken pipeline, and a single green run would have hidden it. Temperature is
not available on current models, so repeated sampling is the only honest way
to measure this — the flake list is the deliverable, not the green tick.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bark.config import PIPELINE_VERSION, SETTINGS, Settings
from bark.evidence import normalize
from bark.ingest import load_transcripts, parse_transcript
from bark.llm import build_client
from bark.pipeline import run as run_pipeline
from bark.store import Store
from bark.trace import Tracer, new_run_id

from .golden import ASSERTIONS, EvalView

DEV_CALLS = [f"call-{i:03d}" for i in range(1, 16)]


def replace_state_dir(settings: Settings, path: Path) -> Settings:
    """A copy of the settings pointed at an isolated state directory."""
    fresh = copy.copy(settings)
    fresh.state_dir = path / "state"
    fresh.logs_dir = path / "logs"
    fresh.ensure_dirs()
    return fresh
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
         "is", "are", "that", "this", "it", "its", "not", "no", "from", "by",
         "at", "as", "so", "customer", "customers", "user", "users", "member",
         "members", "issue", "bug", "feature", "request"}


def _tokens(text: str) -> set[str]:
    return {t for t in normalize(text).split() if t not in _STOP and len(t) > 2}


def label_gist(summary: str) -> str:
    """Label summaries append grading commentary after a semicolon
    ("...: real but trivial; filing it P0 is wrong"). That commentary is
    instruction to the grader, not a description of the ticket, and leaving it
    in dilutes the overlap score against a correctly-worded prediction."""
    return summary.split(";")[0].split(":")[0] if ";" in summary else summary


def overlap(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


# ---------------------------------------------------------------------------
# Aggregate scoring
# ---------------------------------------------------------------------------

@dataclass
class Alignment:
    call_id: str
    label: dict[str, Any] | None
    prediction: dict[str, Any] | None
    kind: str          # "tp" | "fp" | "fn"
    score: float = 0.0
    note: str = ""


def _label_is_actionable(entry: dict[str, Any]) -> bool:
    return entry.get("action") in {"file-new", "file-new-low", "corroborate"}


def align_call(call_id: str, labels: list[dict[str, Any]],
               preds: list[dict[str, Any]], threshold: float = 0.30) -> list[Alignment]:
    """Greedy best-score matching between labelled and predicted items.

    Corroborations match on the exact target key, which is unambiguous.
    New tickets match on title overlap against the label's summary, and every
    pairing is reported with its score so the alignment can be audited rather
    than believed.
    """
    out: list[Alignment] = []
    wanted = [l for l in labels if _label_is_actionable(l)]
    remaining = list(preds)

    # Pass 1: corroborations, by exact key.
    for lab in [l for l in wanted if l["action"] == "corroborate"]:
        target = lab.get("target", "")
        hit = None
        for p in remaining:
            if p["action"] != "corroborate":
                continue
            if target.startswith("PROJ-") and p.get("target_key") == target:
                hit = p
                break
            if not target.startswith("PROJ-"):
                # e.g. "same ticket as call-006": any corroboration counts here,
                # and the cross-call cluster assertion checks the harder part.
                hit = p
                break
        if hit:
            remaining.remove(hit)
            out.append(Alignment(call_id, lab, hit, "tp", 1.0, f"corroborates {target}"))
        else:
            out.append(Alignment(call_id, lab, None, "fn", 0.0, f"expected corroboration of {target}"))

    # Pass 2: new tickets, by title overlap.
    for lab in [l for l in wanted if l["action"] in {"file-new", "file-new-low"}]:
        best, best_score = None, 0.0
        for p in remaining:
            if p["action"] not in {"file-new", "enablement"}:
                continue
            score = overlap(label_gist(lab.get("summary", "")),
                            p["candidate"]["title"] + " " + p["candidate"]["problem"])
            if score > best_score:
                best, best_score = p, score
        if best is not None and best_score >= threshold:
            remaining.remove(best)
            out.append(Alignment(call_id, lab, best, "tp", best_score,
                                 f"'{best['candidate']['title'][:60]}'"))
        else:
            out.append(Alignment(call_id, lab, None, "fn", best_score,
                                 f"no prediction matched '{lab.get('summary', '')[:60]}'"))

    # Anything left over is a false positive: a ticket the labels do not want.
    for p in remaining:
        out.append(Alignment(call_id, None, p, "fp", 0.0,
                             f"unexpected {p['action']}: '{p['candidate']['title'][:60]}'"))
    return out


def score_run(decisions: list[dict[str, Any]], labels: dict[str, Any]) -> dict[str, Any]:
    by_call: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in decisions:
        if d["action"] in {"file-new", "corroborate", "enablement"}:
            by_call[d["call_id"]].append(d)

    alignments: list[Alignment] = []
    for call_id in DEV_CALLS:
        alignments.extend(align_call(call_id, labels.get(call_id, []), by_call.get(call_id, [])))

    tp = sum(1 for a in alignments if a.kind == "tp")
    fp = sum(1 for a in alignments if a.kind == "fp")
    fn = sum(1 for a in alignments if a.kind == "fn")
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "alignments": alignments,
    }


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def one_pass(settings: Settings, args: argparse.Namespace, pass_no: int) -> dict[str, Any]:
    """One independent sample.

    Each pass runs against its OWN state directory. This is not tidiness: the
    pipeline is idempotent, so a second pass sharing pass 1's issue store would
    correctly resolve every candidate as a duplicate of the ticket pass 1 filed
    and produce zero new tickets. Measuring "stability" that way measures the
    de-duplication layer, not the model, and reports a catastrophic-looking
    flake rate for a system that is behaving perfectly. A stability sample has
    to be a cold start.
    """
    run_id = new_run_id()
    if (getattr(args, "repeat", 1) or 1) > 1:
        pass_dir = Path(tempfile.mkdtemp(prefix=f"bark-eval-pass{pass_no}-"))
        settings = replace_state_dir(settings, pass_dir)
    tracer = Tracer(settings, run_id=f"{run_id}-eval{pass_no}")
    multi_pass = (getattr(args, "repeat", 1) or 1) > 1
    llm = build_client(settings, provider=settings.provider,
                       record=getattr(args, "record", False) and not multi_pass,
                       replay=getattr(args, "replay", False),
                       # Multi-pass means "sample the model N times". Serving a
                       # cassette would replay one answer N times and report
                       # perfect stability that nobody measured.
                       bypass_cassettes=multi_pass and not getattr(args, "replay", False),
                       tracer=tracer)
    store = Store(settings)
    if args.fresh:
        store.cache = {}
    result = run_pipeline(settings, llm, only=DEV_CALLS, tracer=tracer, store=store)

    decisions = [d for d in store.decisions.values() if d.get("run_id", "").startswith(run_id)]
    if not decisions:
        decisions = list(store.decisions.values())

    transcripts = {p.stem: parse_transcript(p)
                   for p in load_transcripts(settings.transcripts_dir, DEV_CALLS)}
    view = EvalView(decisions, transcripts,
                    {k: {"sources": v.sources} for k, v in store.issues.items()})

    golden = []
    for a in ASSERTIONS:
        try:
            outcome = a.check(view)
        except Exception as exc:  # noqa: BLE001 - a broken check is a failure, not a crash
            outcome = type("O", (), {"passed": False, "detail": f"check raised {type(exc).__name__}: {exc}"})()
        golden.append({"name": a.name, "passed": bool(outcome.passed), "detail": outcome.detail,
                       "label_basis": a.label_basis, "grader_risk": a.grader_risk})

    metrics = score_run(decisions, args._labels)
    return {
        "pass_no": pass_no, "run_id": run_id, "golden": golden, "metrics": metrics,
        "llm_calls": llm.calls, "failures": result.failures,
        "decisions": len(decisions),
    }


def main(args: argparse.Namespace) -> int:
    settings = SETTINGS
    if getattr(args, "provider", None):
        settings.provider = args.provider
    if getattr(args, "model", None):
        settings.model = args.model
    if getattr(args, "concurrency", None):
        settings.concurrency = args.concurrency
    settings.ensure_dirs()

    labels_doc = json.loads(Path(settings.dev_labels_path).read_text(encoding="utf-8"))
    args._labels = labels_doc["labels"]
    args.fresh = getattr(args, "fresh", False) or (getattr(args, "repeat", 1) or 1) > 1

    passes = [one_pass(settings, args, i + 1) for i in range(max(1, args.repeat or 1))]

    if args.json:
        print(json.dumps(
            [{k: v for k, v in p.items() if k != "metrics"} | {
                "metrics": {k: v for k, v in p["metrics"].items() if k != "alignments"}}
             for p in passes], indent=2))
        return 0

    n = len(passes)
    print(f"\nEVAL · pipeline {PIPELINE_VERSION} · dev set calls 001–015 · {n} pass(es)")
    print(f"provider={settings.provider} model={settings.model}")
    if n > 1:
        print("each pass is a COLD START: isolated state directory, no extraction\n"
              "cache, no cassettes. An independent sample of a non-deterministic model.")
    print()

    # ---- golden assertions -------------------------------------------------
    rates: dict[str, list[bool]] = defaultdict(list)
    details: dict[str, str] = {}
    basis: dict[str, tuple[str, str]] = {}
    for p in passes:
        for g in p["golden"]:
            rates[g["name"]].append(g["passed"])
            if not g["passed"]:
                details[g["name"]] = g["detail"]
            basis[g["name"]] = (g["label_basis"], g["grader_risk"])

    stable_pass = [k for k, v in rates.items() if all(v)]
    stable_fail = [k for k, v in rates.items() if not any(v)]
    flaky = [k for k, v in rates.items() if any(v) and not all(v)]

    print(f"GOLDEN ASSERTIONS  {len(stable_pass)}/{len(rates)} pass on every run")
    print("─" * 78)
    for name in rates:
        hits = sum(rates[name])
        mark = "PASS" if hits == n else ("FAIL" if hits == 0 else "FLAKY")
        rate = f"{hits}/{n}"
        print(f"  [{mark:5}] {rate:>5}  {name}")
        if mark != "PASS":
            print(f"           why: {details.get(name, '')[:150]}")
            print(f"           label: {basis[name][0]}")
            if mark == "FLAKY":
                print(f"           grader risk: {basis[name][1]}")

    # ---- aggregate metrics -------------------------------------------------
    print()
    print("AGGREGATE (greedy alignment against the labelled actionable items)")
    print("─" * 78)
    for key in ("precision", "recall", "f1"):
        vals = [p["metrics"][key] for p in passes]
        if n > 1:
            print(f"  {key:9} mean {statistics.mean(vals):.3f}  "
                  f"min {min(vals):.3f}  max {max(vals):.3f}")
        else:
            print(f"  {key:9} {vals[0]:.3f}")
    tps = [p["metrics"]["tp"] for p in passes]
    fps = [p["metrics"]["fp"] for p in passes]
    fns = [p["metrics"]["fn"] for p in passes]
    print(f"  matched   {statistics.mean(tps):.1f} · missed {statistics.mean(fns):.1f} · "
          f"unexpected {statistics.mean(fps):.1f}  (mean over {n} pass(es))")

    print()
    print("ALIGNMENT (last pass — check these mappings by hand)")
    print("─" * 78)
    for a in passes[-1]["metrics"]["alignments"]:
        sym = {"tp": "ok ", "fp": "+++", "fn": "---"}[a.kind]
        score = f"{a.score:.2f}" if a.kind == "tp" else "    "
        print(f"  {sym} {a.call_id}  {score}  {a.note[:88]}")

    if failures := [f for p in passes for f in p["failures"]]:
        print(f"\n{len(failures)} transcript failure(s) during eval:")
        for f in failures[:5]:
            print(f"  {f['call_id']} [{f['stage']}] {f['error'][:100]}")

    print()
    if flaky:
        print(f"{len(flaky)} FLAKY assertion(s): {', '.join(flaky)}")
        print("A case that passes sometimes is not passing. Treat these as failures.")
    if stable_fail:
        print(f"{len(stable_fail)} assertion(s) fail on every run: {', '.join(stable_fail)}")
    if not flaky and not stable_fail:
        print(f"All {len(rates)} golden assertions passed on all {n} run(s).")

    return 0 if (not flaky and not stable_fail) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--json", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--concurrency", type=int)
    sys.exit(main(p.parse_args()))
