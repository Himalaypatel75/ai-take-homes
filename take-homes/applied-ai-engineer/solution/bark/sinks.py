"""Idempotent wrappers around the deliberately-naive Jira and Slack stubs.

The stubs will happily record the same ticket twice. Everything that makes a
write safe to repeat is here:

  * `idem_key` is derived from stable identity, not from the payload's wording,
    so a re-run that phrases the description slightly differently still
    resolves to the same key.
  * The key is embedded *in the payload*. The stub passes unknown fields
    through to its record, which means the outbox itself is self-describing
    and crash reconciliation can read the truth back out of the sink rather
    than trusting our own bookkeeping.
  * Every write is bracketed by a WAL intent/commit pair.
  * A final injection scan runs immediately before the call. If it fires here,
    something upstream is broken and the write is refused rather than filtered.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import EXERCISE_DIR
from .injection import assert_clean_payload
from .models import stable_json
from .store import Store


def _load_stub(name: str):
    """Import the provided stubs without requiring the exercise folder to be a
    package (the brief says keep the original files unchanged)."""
    path = Path(EXERCISE_DIR) / "stubs" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_bark_stub_{name}", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load stub at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def idem_key(kind: str, *parts: str) -> str:
    return f"{kind}:{hashlib.sha256(stable_json(list(parts)).encode()).hexdigest()[:20]}"


@dataclass
class WriteResult:
    idem_key: str
    sink: str
    skipped: bool
    record: dict[str, Any]
    reason: str = ""


class IdempotentSinks:
    def __init__(self, store: Store, tracer: Any | None = None, *, dry_run: bool = False) -> None:
        self.store = store
        self.tracer = tracer
        self.dry_run = dry_run
        self._jira = None
        self._slack = None

    @property
    def jira(self):
        if self._jira is None:
            self._jira = _load_stub("jira_stub")
        return self._jira

    @property
    def slack(self):
        if self._slack is None:
            self._slack = _load_stub("slack_stub")
        return self._slack

    # -- crash recovery ----------------------------------------------------

    def reconcile(self) -> list[str]:
        """Resolve writes that were started but never confirmed.

        A pending intent means the process died somewhere around the call. We
        do not guess: we look in the outbox for a record carrying that
        idem_key. Present => the write landed, mark it committed. Absent =>
        it never landed, clear the intent so the next publish retries it.
        """
        resolved: list[str] = []
        pending = self.store.unresolved_intents()
        if not pending:
            return resolved

        seen = self._scan_outboxes()
        for key, intent in pending:
            if key in seen:
                self.store.wal_commit(key, seen[key])
                resolved.append(f"{key}: found in outbox, marked committed")
            else:
                self.store.wal_abort(key, "no outbox record found; safe to retry")
                self.store.ledger.pop(key, None)
                resolved.append(f"{key}: no outbox record, cleared for retry")
            if self.tracer:
                self.tracer.event("sink.reconcile", idem_key=key,
                                  outcome="committed" if key in seen else "cleared",
                                  sink=intent.get("sink"))
        self.store.flush()
        return resolved

    def _scan_outboxes(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        outbox = Path(EXERCISE_DIR) / "stubs" / "outbox"
        for name in ("jira.jsonl", "slack.jsonl"):
            p = outbox / name
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if k := rec.get("idem_key"):
                    found[k] = rec
        return found

    # -- writes ------------------------------------------------------------

    def _write(self, sink: str, key: str, payload: dict[str, Any], fn: Callable[[dict], dict]) -> WriteResult:
        if prior := self.store.already_written(key):
            if self.tracer:
                self.tracer.event("sink.skip_duplicate", sink=sink, idem_key=key,
                                  reason_code="idempotent_skip")
            return WriteResult(key, sink, skipped=True, record=prior.get("result", {}),
                               reason="already written in a previous run")

        assert_clean_payload(payload, where=f"{sink}.write")

        if self.dry_run:
            if self.tracer:
                self.tracer.event("sink.dry_run", sink=sink, idem_key=key)
            return WriteResult(key, sink, skipped=True, record={"dry_run": True},
                               reason="dry run: nothing written")

        digest = hashlib.sha256(stable_json(payload).encode()).hexdigest()[:16]
        self.store.wal_begin(key, sink, digest)
        try:
            record = fn({**payload, "idem_key": key})
        except Exception as exc:
            self.store.wal_abort(key, f"{type(exc).__name__}: {exc}")
            if self.tracer:
                self.tracer.event("sink.error", sink=sink, idem_key=key, error=str(exc)[:300])
            raise
        self.store.wal_commit(key, record)
        if self.tracer:
            self.tracer.event("sink.write", sink=sink, idem_key=key,
                              ref=record.get("key") or record.get("ts"))
        return WriteResult(key, sink, skipped=False, record=record)

    def create_issue(self, payload: dict[str, Any]) -> WriteResult:
        key = payload.get("idem_key") or idem_key("jira", payload.get("summary", ""))
        return self._write("jira", key, payload, self.jira.create_issue)

    def post_message(self, payload: dict[str, Any]) -> WriteResult:
        key = payload.get("idem_key") or idem_key("slack", payload.get("text", ""))
        return self._write("slack", key, payload, self.slack.post_message)
