"""Structured tracing, run metrics, and the drift alarms.

The brief's bar for observability is specific: if this ran unattended and
silently started mis-filing, or silently stopped, someone should be able to
tell *from the output* — and should be able to distinguish a genuine miss from
the grader being wrong. That drives three things:

  1. Every stage emits an event with a `reason_code`, so a decision can be
     replayed from the trace without re-running the model. "Why is there no
     ticket for call-009?" is answerable by grep, and the answer distinguishes
     "the model never proposed one" from "it was proposed and dropped for
     unverifiable evidence" from "it was suppressed as a duplicate of X".

  2. Every run appends a summary of its counters to logs/runs.jsonl.

  3. Each run's counters are compared against the trailing baseline. Rates
     that move sharply raise a WARN in the run summary and a non-zero exit
     from `bark health`. Both directions matter: a jump in new tickets is
     mis-filing, a collapse to zero is a silent stop.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import PIPELINE_VERSION, Settings
from .store import append_jsonl, read_jsonl


def new_run_id() -> str:
    return f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"


@dataclass
class Tracer:
    settings: Settings
    run_id: str
    stream_to_stderr: bool = False
    counters: Counter = field(default_factory=Counter)
    reason_codes: Counter = field(default_factory=Counter)
    _started: float = field(default_factory=time.monotonic)

    @property
    def path(self) -> Path:
        return Path(self.settings.logs_dir) / f"trace-{self.run_id}.jsonl"

    def event(self, name: str, **fields: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": name,
            "elapsed_ms": int((time.monotonic() - self._started) * 1000),
            **fields,
        }
        append_jsonl(self.path, record)
        self.counters[name] += 1
        if rc := fields.get("reason_code"):
            self.reason_codes[rc] += 1
        if self.stream_to_stderr:
            print(f"  · {name} {json.dumps(fields, default=str)[:160]}", file=sys.stderr)

    def count(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._started) * 1000)


# ---------------------------------------------------------------------------
# Run summaries and drift detection
# ---------------------------------------------------------------------------

@dataclass
class DriftAlarm:
    level: str      # "WARN" | "ALARM"
    metric: str
    message: str


def _rate(numer: float, denom: float) -> float:
    return (numer / denom) if denom else 0.0


def summarize_run(tracer: Tracer, settings: Settings, extra: dict[str, Any]) -> dict[str, Any]:
    c = tracer.counters
    processed = extra.get("transcripts_processed", 0)
    return {
        "run_id": tracer.run_id,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": PIPELINE_VERSION,
        "duration_ms": tracer.elapsed_ms(),
        "settings": settings.fingerprint(),
        "counters": dict(c),
        "reason_codes": dict(tracer.reason_codes),
        **extra,
        "rates": {
            "file_new_per_call": round(_rate(extra.get("action_file_new", 0), processed), 4),
            "corroborate_per_call": round(_rate(extra.get("action_corroborate", 0), processed), 4),
            "candidates_per_call": round(_rate(extra.get("candidates_total", 0), processed), 4),
            "evidence_drop_rate": round(
                _rate(extra.get("dropped_evidence", 0), max(1, extra.get("candidates_total", 0))), 4
            ),
            "error_rate": round(_rate(extra.get("transcripts_failed", 0), max(1, processed)), 4),
            "candidate_error_rate": round(
                _rate(extra.get("candidates_failed", 0), max(1, extra.get("candidates_total", 0))), 4),
        },
    }


def detect_drift(summary: dict[str, Any], history: list[dict[str, Any]], settings: Settings) -> list[DriftAlarm]:
    """Compare this run against the trailing baseline.

    Deliberately rate-based, not count-based: a run over 15 transcripts and a
    run over 140 are otherwise incomparable.
    """
    alarms: list[DriftAlarm] = []
    processed = summary.get("transcripts_processed", 0)

    if processed == 0:
        alarms.append(DriftAlarm("ALARM", "transcripts_processed",
                                 "processed 0 transcripts — the input path is empty or unreadable"))
        return alarms

    if summary["rates"]["error_rate"] > 0.1:
        alarms.append(DriftAlarm(
            "WARN", "error_rate",
            f"{summary['rates']['error_rate']:.0%} of transcripts failed "
            f"({summary.get('transcripts_failed')} of {processed})"))

    if summary["rates"]["evidence_drop_rate"] > 0.25:
        alarms.append(DriftAlarm(
            "WARN", "evidence_drop_rate",
            f"{summary['rates']['evidence_drop_rate']:.0%} of candidates cited evidence that could "
            "not be found in the transcript — extraction quality may have regressed"))

    baseline = [h for h in history if h.get("transcripts_processed", 0) > 0][-settings.drift_baseline_runs:]
    if len(baseline) < 2:
        return alarms

    for metric in ("file_new_per_call", "candidates_per_call"):
        past = [h["rates"][metric] for h in baseline if metric in h.get("rates", {})]
        if not past:
            continue
        mean = sum(past) / len(past)
        now = summary["rates"][metric]
        if mean == 0 and now == 0:
            continue
        if mean == 0:
            alarms.append(DriftAlarm("WARN", metric,
                                     f"{metric} rose to {now:.3f} from a baseline of 0"))
            continue
        delta = abs(now - mean) / mean
        if delta >= settings.drift_warn_ratio:
            direction = "up" if now > mean else "down"
            level = "ALARM" if (now == 0 and mean > 0) else "WARN"
            alarms.append(DriftAlarm(
                level, metric,
                f"{metric} moved {direction} {delta:.0%} vs the trailing "
                f"{len(baseline)}-run baseline ({now:.3f} vs {mean:.3f})"))

    return alarms


def record_run(summary: dict[str, Any], settings: Settings) -> list[DriftAlarm]:
    runs_path = Path(settings.logs_dir) / "runs.jsonl"
    history = list(read_jsonl(runs_path))
    alarms = detect_drift(summary, history, settings)
    summary["alarms"] = [{"level": a.level, "metric": a.metric, "message": a.message} for a in alarms]
    append_jsonl(runs_path, summary)
    return alarms
