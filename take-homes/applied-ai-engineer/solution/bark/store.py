"""Durable state: what we know, what we've decided, what we've written.

Idempotency lives here, and it is deliberately three independent layers,
because each one fails in a different way:

  L1  Extraction cache, keyed by transcript content hash + pipeline version.
      A re-run over unchanged transcripts makes zero model calls. This is the
      cheap layer and the one that makes re-running free rather than merely
      safe. Edit a transcript, or bump PIPELINE_VERSION, and it correctly
      misses.

  L2  Semantic de-duplication against the issue store. This is what protects
      re-runs where L1 legitimately missed (transcript edited, cache cleared,
      prompt changed). The ticket we filed last run is in the corpus this run,
      so the same report resolves to "corroborate" instead of a twin ticket.
      Corroboration is itself idempotent: (issue_id, call_id) is a set.

  L3  Sink ledger + write-ahead log, keyed by `idem_key`. The last line of
      defence, and the only one that survives a crash mid-write. Before a
      write we journal intent; after it we journal completion. On startup an
      intent with no completion is reconciled against the outbox by looking
      for its idem_key, so a process killed between the API call and the
      bookkeeping does not double-write on restart.

All files are JSON/JSONL written atomically (temp file + os.replace) so a
crash cannot leave a half-written state file behind.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import PIPELINE_VERSION, Settings
from .models import stable_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, record: dict[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if fsync:
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A torn final line from a hard kill: skip it rather than
                    # refusing to start. The WAL reconciler handles the gap.
                    continue


# ---------------------------------------------------------------------------
# Issues created by this pipeline
# ---------------------------------------------------------------------------

@dataclass
class TrackedIssue:
    issue_id: str                       # our stable id, e.g. BB-0007
    type: str
    summary: str
    description: str
    priority: str
    status: str = "proposed"            # proposed -> approved -> filed | rejected
    jira_key: str | None = None         # assigned by the sink once filed
    sources: list[dict[str, Any]] = field(default_factory=list)   # corroborations
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    @property
    def accounts(self) -> list[str]:
        return sorted({s.get("account", "") for s in self.sources if s.get("account")})

    @property
    def call_ids(self) -> list[str]:
        return sorted({s.get("call_id", "") for s in self.sources if s.get("call_id")})


class Store:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dir = Path(settings.state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.issues_path = self.dir / "issues.json"
        self.cache_path = self.dir / "extraction_cache.json"
        self.decisions_path = self.dir / "decisions.json"
        self.ledger_path = self.dir / "sink_ledger.json"
        self.wal_path = self.dir / "wal.jsonl"

        # Phase 1 runs in a thread pool, so cache writes and checkpoint flushes
        # need a lock. Dict assignment is atomic under the GIL; the file write
        # is not.
        self._lock = threading.Lock()
        self.issues: dict[str, TrackedIssue] = {}
        self.cache: dict[str, Any] = {}
        self.decisions: dict[str, dict[str, Any]] = {}
        self.ledger: dict[str, dict[str, Any]] = {}
        self._load()

    # -- persistence -------------------------------------------------------

    def _load(self) -> None:
        if self.issues_path.exists():
            raw = json.loads(self.issues_path.read_text(encoding="utf-8"))
            self.issues = {k: TrackedIssue(**v) for k, v in raw.items()}
        if self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        if self.decisions_path.exists():
            self.decisions = json.loads(self.decisions_path.read_text(encoding="utf-8"))
        if self.ledger_path.exists():
            self.ledger = json.loads(self.ledger_path.read_text(encoding="utf-8"))

    def flush(self) -> None:
        atomic_write_text(
            self.issues_path,
            json.dumps({k: asdict(v) for k, v in self.issues.items()}, indent=2, sort_keys=True),
        )
        atomic_write_text(self.cache_path, json.dumps(self.cache, indent=2, sort_keys=True))
        atomic_write_text(self.decisions_path, json.dumps(self.decisions, indent=2, sort_keys=True, default=str))
        atomic_write_text(self.ledger_path, json.dumps(self.ledger, indent=2, sort_keys=True))

    # -- L1: extraction cache ---------------------------------------------

    def cache_key(self, call_id: str, content_sha256: str, model: str) -> str:
        return stable_json({"c": call_id, "h": content_sha256, "m": model, "v": PIPELINE_VERSION})

    def get_extraction(self, key: str) -> dict[str, Any] | None:
        return self.cache.get(key)

    def put_extraction(self, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self.cache[key] = payload

    def checkpoint_cache(self) -> None:
        """Persist just the extraction cache, mid-run.

        Extraction is the expensive part: a full-corpus phase 1 is well over an
        hour of model time. Flushing only at the end means a crash at minute 90
        throws all of it away and the retry starts from zero. Checkpointing
        makes the work resumable at the granularity of a single transcript.
        """
        with self._lock:
            snapshot = dict(self.cache)
        atomic_write_text(self.cache_path, json.dumps(snapshot, indent=2, sort_keys=True))

    # -- issues ------------------------------------------------------------

    def next_issue_id(self) -> str:
        n = 1 + max((int(k.split("-")[1]) for k in self.issues), default=0)
        return f"BB-{n:04d}"

    def create_issue(self, issue: TrackedIssue) -> TrackedIssue:
        self.issues[issue.issue_id] = issue
        return issue

    def add_source(self, issue_id: str, source: dict[str, Any]) -> bool:
        """Attach a corroborating call. Returns True if this was new.

        Set semantics on (issue_id, call_id) is what makes corroboration
        idempotent: replaying the same call adds nothing.
        """
        issue = self.issues.get(issue_id)
        if issue is None:
            return False
        if any(s.get("call_id") == source.get("call_id") for s in issue.sources):
            return False
        issue.sources.append(source)
        issue.updated_at = _utc_now()
        return True

    def find_by_jira_key(self, key: str) -> TrackedIssue | None:
        for issue in self.issues.values():
            if issue.jira_key == key:
                return issue
        return None

    # -- decisions (review queue) -----------------------------------------

    def put_decision(self, decision_id: str, record: dict[str, Any]) -> None:
        existing = self.decisions.get(decision_id)
        if existing and existing.get("review_status") in {"approved", "rejected", "published"}:
            # A human already ruled on this. A re-run refreshes the evidence
            # but must never silently reopen a settled decision.
            record["review_status"] = existing["review_status"]
            record["reviewed_by"] = existing.get("reviewed_by")
            record["reviewed_at"] = existing.get("reviewed_at")
            record["review_note"] = existing.get("review_note")
            record["published_at"] = existing.get("published_at")
        else:
            record.setdefault("review_status", "pending")
        self.decisions[decision_id] = record

    def pending_decisions(self) -> list[dict[str, Any]]:
        return [d for d in self.decisions.values() if d.get("review_status") == "pending"]

    # -- L3: sink ledger + WAL --------------------------------------------

    def already_written(self, idem_key: str) -> dict[str, Any] | None:
        rec = self.ledger.get(idem_key)
        return rec if rec and rec.get("state") == "committed" else None

    def wal_begin(self, idem_key: str, sink: str, payload_digest: str) -> None:
        self.ledger[idem_key] = {
            "state": "pending", "sink": sink, "digest": payload_digest, "at": _utc_now(),
        }
        append_jsonl(
            self.wal_path,
            {"state": "pending", "idem_key": idem_key, "sink": sink,
             "digest": payload_digest, "at": _utc_now()},
            fsync=True,
        )

    def wal_commit(self, idem_key: str, result: dict[str, Any]) -> None:
        self.ledger[idem_key] = {
            **self.ledger.get(idem_key, {}),
            "state": "committed", "result": result, "at": _utc_now(),
        }
        append_jsonl(
            self.wal_path,
            {"state": "committed", "idem_key": idem_key, "result": result, "at": _utc_now()},
            fsync=True,
        )

    def wal_abort(self, idem_key: str, error: str) -> None:
        self.ledger[idem_key] = {
            **self.ledger.get(idem_key, {}), "state": "aborted", "error": error, "at": _utc_now(),
        }
        append_jsonl(
            self.wal_path,
            {"state": "aborted", "idem_key": idem_key, "error": error, "at": _utc_now()},
            fsync=True,
        )

    def unresolved_intents(self) -> list[tuple[str, dict[str, Any]]]:
        """Writes we started and never confirmed. Each is 'maybe delivered'."""
        return [(k, v) for k, v in self.ledger.items() if v.get("state") == "pending"]
