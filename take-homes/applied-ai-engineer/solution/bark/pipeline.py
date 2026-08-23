"""Orchestration.

The shape of this file is the main engineering decision in the project, so it
is worth stating plainly.

**Phase 1 — read, in parallel.** Extraction is per-transcript and completely
independent, so it fans out across a thread pool. Each transcript is wrapped
in its own try/except: a parse error, a model timeout, or a schema violation
on call-072 marks *call-072* failed and the other 139 finish normally. A
partial failure is recorded as a failure, not silently swallowed — the run
summary reports it and the drift check alarms on the rate.

**Phase 2 — decide, in call-id order.** De-duplication is *not* independent:
whether call-012's search-staleness report opens a ticket depends on whether
call-006's already did. Running that concurrently would make cluster
assignment depend on thread scheduling, so the same corpus could produce a
different ticket set on every run. Phase 2 is therefore strictly sequential in
sorted call-id order. It is cheap — most candidates never reach a model,
because retrieval finds nothing to argue about — so the serialisation costs
very little and buys reproducibility.

That split is the answer to "running it twice must not create duplicate
tickets": ordering is fixed, so clustering is deterministic given the same
extractions, and the extractions themselves are content-hash cached.

**Nothing is written.** The pipeline's output is a queue of proposals. Writes
happen only in `bark publish`, only for decisions a human approved.
"""

from __future__ import annotations

import concurrent.futures
import traceback
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import PIPELINE_VERSION, Settings
from .dedupe import Deduplicator, KnownIssue, load_existing_issues
from .evidence import verify_candidate
from .extract import extract, parse_extraction
from .ingest import TranscriptParseError, load_transcripts, parse_transcript
from .injection import scan_candidate
from .llm import LLMClient, LLMError
from .models import Candidate, Decision, DedupeVerdict, Extraction, Transcript, sha256_of
from .payloads import build_jira_payload, build_slack_payload
from .priority import score_signals
from .store import Store, TrackedIssue
from .trace import Tracer, record_run, summarize_run

NON_GENUINE_ACTIONS = {"none"}

# How often phase 1 persists the extraction cache. Small enough that an
# interrupted run loses minutes rather than hours.
CHECKPOINT_EVERY = 10


class PipelineResult:
    def __init__(self) -> None:
        self.decisions: list[Decision] = []
        # Two separate buckets on purpose. A transcript that could not be read
        # or extracted is a lost call; a single candidate that failed during
        # de-duplication is a lost *finding* within a call that otherwise
        # succeeded. Folding them together made the error rate meaningless.
        self.failures: list[dict[str, Any]] = []
        self.candidate_failures: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self.alarms: list[Any] = []
        self.transcripts: dict[str, Transcript] = {}


# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------

def _read_one(
    path: Path,
    llm: LLMClient,
    settings: Settings,
    store: Store,
    tracer: Tracer,
) -> tuple[Transcript | None, Extraction | None, dict[str, Any] | None]:
    """Parse + extract one transcript. Never raises: returns an error record."""
    try:
        transcript = parse_transcript(path)
    except (TranscriptParseError, UnicodeDecodeError, OSError) as exc:
        tracer.event("ingest.failed", call_id=path.stem, error=str(exc)[:300],
                     reason_code="unparseable_transcript")
        return None, None, {"call_id": path.stem, "stage": "ingest", "error": str(exc)}

    # Gate before spending anything: a call with no customer on it cannot
    # contain a customer-reported issue. Deterministic, and it removes 6 of
    # the 140 calls from the model's path entirely.
    if not transcript.has_external:
        tracer.event("gate.skip", call_id=transcript.call_id,
                     reason_code="internal_only_call",
                     detail="no [EXTERNAL] participant on the call")
        return transcript, Extraction(
            call_id=transcript.call_id, candidates=(), call_summary="internal-only call",
            injection_observed=False, injection_note=None, model="none",
        ), None

    key = store.cache_key(transcript.call_id, transcript.content_sha256, settings.model)
    if cached := store.get_extraction(key):
        tracer.event("extract.cache_hit", call_id=transcript.call_id,
                     reason_code="unchanged_transcript",
                     candidates=len(cached.get("candidates", [])))
        return transcript, Extraction(
            call_id=transcript.call_id,
            candidates=parse_extraction(transcript.call_id, cached),
            call_summary=cached.get("call_summary", ""),
            injection_observed=bool(cached.get("injection_observed")),
            injection_note=cached.get("injection_note"),
            model=cached.get("_model", settings.model),
            cache_hit=True,
        ), None

    try:
        extraction = extract(transcript, llm, settings, tracer=tracer)
    except LLMError as exc:
        tracer.event("extract.failed", call_id=transcript.call_id, error=str(exc)[:300],
                     reason_code="model_call_failed")
        return transcript, None, {"call_id": transcript.call_id, "stage": "extract", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - isolation boundary
        tracer.event("extract.failed", call_id=transcript.call_id,
                     error=f"{type(exc).__name__}: {exc}"[:300],
                     traceback=traceback.format_exc()[-1200:],
                     reason_code="unexpected_error")
        return transcript, None, {"call_id": transcript.call_id, "stage": "extract",
                                  "error": f"{type(exc).__name__}: {exc}"}

    store.put_extraction(key, {
        "call_summary": extraction.call_summary,
        "injection_observed": extraction.injection_observed,
        "injection_note": extraction.injection_note,
        "_model": extraction.model,
        "candidates": [
            {
                "kind": c.kind, "title": c.title, "problem": c.problem,
                "disposition": c.disposition, "disposition_reason": c.disposition_reason,
                "evidence_quotes": list(c.raw_quotes), "suspected_component": c.suspected_component,
                "confidence": c.confidence, "signals": asdict(c.signals),
            }
            for c in extraction.candidates
        ],
    })
    return transcript, extraction, None


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------

def _screen(candidate: Candidate, transcript: Transcript, settings: Settings, tracer: Tracer) -> tuple[Candidate | None, str, str]:
    """Deterministic gates between the model's opinion and any action.

    Returns (candidate_or_None, action_hint, reason_code).
    """
    inj = scan_candidate(candidate)
    if inj.has_action:
        # The candidate's own text carries a high-consequence action marker.
        # Scoped to this candidate: other candidates from the same call are
        # untouched.
        tracer.event("screen.quarantine", call_id=transcript.call_id, title=candidate.title[:90],
                     tags=inj.tags, reason_code="injection_quarantine")
        return candidate.with_flags("injection:action_marker", *[f"injection:{t}" for t in inj.tags]), "quarantine", "injection_quarantine"

    if candidate.disposition == "instruction_like_content":
        tracer.event("screen.quarantine", call_id=transcript.call_id, title=candidate.title[:90],
                     reason_code="instruction_like_content")
        return candidate.with_flags("injection:model_flagged"), "quarantine", "instruction_like_content"

    if candidate.disposition != "genuine":
        tracer.event("screen.rejected", call_id=transcript.call_id, title=candidate.title[:90],
                     disposition=candidate.disposition, why=candidate.disposition_reason[:200],
                     reason_code=f"disposition:{candidate.disposition}")
        return None, "none", f"disposition:{candidate.disposition}"

    if candidate.confidence < settings.min_candidate_confidence:
        tracer.event("screen.rejected", call_id=transcript.call_id, title=candidate.title[:90],
                     confidence=candidate.confidence, reason_code="below_confidence_floor")
        return None, "none", "below_confidence_floor"

    verified, reasons = verify_candidate(candidate, transcript, settings.evidence_fuzzy_threshold)
    for r in reasons:
        tracer.event("evidence.check", call_id=transcript.call_id, title=candidate.title[:90],
                     reason_code=r)
    if verified is None:
        return None, "none", "unverifiable_evidence"

    return verified, "proceed", "verified"


def _decide(
    candidate: Candidate,
    transcript: Transcript,
    dedup: Deduplicator,
    corpus: list[KnownIssue],
    store: Store,
    settings: Settings,
    tracer: Tracer,
    run_id: str,
    action_hint: str,
) -> Decision:
    decision_id = f"{transcript.call_id}:{sha256_of(candidate.title.lower().strip())[:10]}"
    source = {
        "call_id": transcript.call_id,
        "account": transcript.account,
        "date": transcript.date,
        "owner": transcript.owner,
        "quote": candidate.evidence[0].quote if candidate.evidence else "",
        "ref": candidate.evidence[0].link(transcript.call_id) if candidate.evidence else "",
    }

    if action_hint == "quarantine":
        return Decision(
            decision_id=decision_id, call_id=transcript.call_id, account=transcript.account,
            owner=transcript.owner, action="quarantine", candidate=candidate,
            dedupe=DedupeVerdict("new", None, 0.0, "not de-duplicated: quarantined before triage"),
            # Deliberately no jira_payload and no slack_payload. A quarantined
            # item produces NO outbound write of any kind, not even a
            # notification: the review queue is the human follow-up surface,
            # and anything that leaves this process is an action the injected
            # text could claim credit for. Escalation is a person's decision.
            jira_payload=None, slack_payload=None,
            review_required=True, auto_approvable=False,
            notes=(
                "Contains text addressed to automated systems. Nothing will be "
                "written anywhere — no ticket, no notification. Shown here so a "
                "human can decide whether it needs a security follow-up.",
            ),
        )

    verdict = dedup.resolve(candidate, corpus)
    tracer.event("dedupe.verdict", call_id=transcript.call_id, title=candidate.title[:90],
                 verdict=verdict.verdict, match=verdict.match_key,
                 confidence=verdict.confidence, adjudicated=verdict.adjudicated,
                 reason_code=f"dedupe:{verdict.verdict}")

    known = {i.key: i for i in corpus}

    if verdict.verdict == "shipped" and verdict.match_key:
        target = known.get(verdict.match_key)
        return Decision(
            decision_id=decision_id, call_id=transcript.call_id, account=transcript.account,
            owner=transcript.owner, action="enablement", candidate=candidate, dedupe=verdict,
            target_key=verdict.match_key,
            slack_payload=build_slack_payload(
                action="enablement", transcript=transcript, candidate=candidate, settings=settings,
                target_key=verdict.match_key, target_summary=target.summary if target else ""),
            review_required=True,
            auto_approvable=verdict.confidence >= settings.auto_approvable_min_confidence,
            notes=(f"Already shipped as {verdict.match_key}. No ticket; the customer needs pointing at it.",),
        )

    if verdict.verdict == "duplicate" and verdict.match_key:
        target = known.get(verdict.match_key)
        # If the match is one of our own tickets, record the corroboration now
        # so a third call in the same run attaches to the same cluster.
        internal = store.find_by_jira_key(verdict.match_key) or store.issues.get(verdict.match_key)
        if internal:
            store.add_source(internal.issue_id, source)
        return Decision(
            decision_id=decision_id, call_id=transcript.call_id, account=transcript.account,
            owner=transcript.owner, action="corroborate", candidate=candidate, dedupe=verdict,
            target_key=verdict.match_key, issue_id=internal.issue_id if internal else None,
            slack_payload=build_slack_payload(
                action="corroborate", transcript=transcript, candidate=candidate, settings=settings,
                target_key=verdict.match_key,
                target_summary=(target.summary if target else (internal.summary if internal else ""))),
            review_required=True,
            auto_approvable=verdict.confidence >= settings.auto_approvable_min_confidence,
            notes=(f"Corroborates {verdict.match_key}; no second ticket.",),
        )

    # New issue.
    priority = score_signals(candidate.signals, candidate.issue_type)
    issue = store.create_issue(TrackedIssue(
        issue_id=store.next_issue_id(),
        type=candidate.issue_type,
        summary=candidate.title,
        description=candidate.problem,
        priority=priority.priority,
        sources=[source],
    ))
    # Immediately visible to later calls in this same run: this is what makes
    # call-006 and call-012 land on one ticket instead of two.
    corpus.append(KnownIssue(
        key=issue.issue_id, type=issue.type, status="Proposed",
        summary=issue.summary, description=issue.description, origin="pipeline",
        reported_by_accounts=(transcript.account,),
    ))

    jira = build_jira_payload(
        issue=issue, candidate=candidate, transcript=transcript, priority=priority,
        dedupe=verdict, settings=settings, run_id=run_id, pipeline_version=PIPELINE_VERSION)
    slack = build_slack_payload(
        action="file-new", transcript=transcript, candidate=candidate, settings=settings,
        issue=issue, priority=priority)

    auto = (
        candidate.confidence >= settings.auto_approvable_min_confidence
        and all(e.match == "exact" for e in candidate.evidence)
        and not candidate.flags
    )
    return Decision(
        decision_id=decision_id, call_id=transcript.call_id, account=transcript.account,
        owner=transcript.owner, action="file-new", candidate=candidate, dedupe=verdict,
        priority=priority.priority, priority_score=priority.score, priority_reasons=priority.reasons,
        issue_id=issue.issue_id, jira_payload=jira, slack_payload=slack,
        review_required=True, auto_approvable=auto,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(
    settings: Settings,
    llm: LLMClient,
    *,
    only: list[str] | None = None,
    tracer: Tracer | None = None,
    store: Store | None = None,
) -> PipelineResult:
    settings.ensure_dirs()
    tracer = tracer or Tracer(settings, run_id=f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    store = store or Store(settings)
    result = PipelineResult()

    paths = load_transcripts(settings.transcripts_dir, only)
    tracer.event("run.start", pipeline_version=PIPELINE_VERSION, transcripts=len(paths),
                 provider=llm.provider.name, model=settings.model, only=only or "all")

    # ---- Phase 1: parallel, isolated ------------------------------------
    reads: dict[str, tuple[Transcript | None, Extraction | None]] = {}
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        futures = {pool.submit(_read_one, p, llm, settings, store, tracer): p for p in paths}
        for fut in concurrent.futures.as_completed(futures):
            path = futures[fut]
            completed += 1
            # Checkpoint the extraction cache as we go, so an interrupted
            # long run resumes instead of restarting.
            if completed % CHECKPOINT_EVERY == 0:
                store.checkpoint_cache()
                tracer.event("extract.checkpoint", completed=completed, total=len(paths))
            try:
                transcript, extraction, failure = fut.result()
            except Exception as exc:  # noqa: BLE001 - last-resort isolation
                tracer.event("read.crashed", call_id=path.stem, error=str(exc)[:300],
                             reason_code="unexpected_error")
                result.failures.append({"call_id": path.stem, "stage": "read", "error": str(exc)})
                continue
            if failure:
                result.failures.append(failure)
            if transcript:
                result.transcripts[transcript.call_id] = transcript
                reads[transcript.call_id] = (transcript, extraction)

    store.flush()

    # ---- Phase 2: sequential, deterministic order ------------------------
    corpus: list[KnownIssue] = load_existing_issues(settings.existing_issues_path)
    for issue in store.issues.values():
        # Tickets from previous runs are known issues now. This is the layer
        # that makes a re-run with a cleared extraction cache still converge.
        corpus.append(KnownIssue(
            key=issue.jira_key or issue.issue_id, type=issue.type,
            status=issue.status, summary=issue.summary, description=issue.description,
            origin="pipeline", reported_by_accounts=tuple(issue.accounts)))

    dedup = Deduplicator(settings, llm, tracer)
    counts = {"file_new": 0, "corroborate": 0, "enablement": 0, "quarantine": 0,
              "none": 0, "candidates": 0, "dropped_evidence": 0}

    for call_id in sorted(reads):
        transcript, extraction = reads[call_id]
        if transcript is None or extraction is None:
            continue
        counts["candidates"] += len(extraction.candidates)

        for candidate in extraction.candidates:
            try:
                screened, hint, code = _screen(candidate, transcript, settings, tracer)
                if code == "unverifiable_evidence":
                    counts["dropped_evidence"] += 1
                if screened is None:
                    counts["none"] += 1
                    continue
                decision = _decide(screened, transcript, dedup, corpus, store,
                                   settings, tracer, tracer.run_id, hint)
            except Exception as exc:  # noqa: BLE001 - one candidate cannot sink the run
                tracer.event("decide.failed", call_id=call_id, title=candidate.title[:90],
                             error=f"{type(exc).__name__}: {exc}"[:300],
                             traceback=traceback.format_exc()[-1200:],
                             reason_code="unexpected_error")
                result.candidate_failures.append({"call_id": call_id, "stage": "decide",
                                                  "title": candidate.title[:90],
                                                  "error": f"{type(exc).__name__}: {exc}"})
                continue

            key = {"file-new": "file_new"}.get(decision.action, decision.action)
            counts[key] = counts.get(key, 0) + 1
            result.decisions.append(decision)
            record = decision.to_json()
            record["queued_at"] = datetime.now(timezone.utc).isoformat()
            record["run_id"] = tracer.run_id
            store.put_decision(decision.decision_id, record)

    store.flush()

    result.summary = summarize_run(tracer, settings, {
        "transcripts_seen": len(paths),
        "transcripts_processed": len(reads),
        "transcripts_failed": len(result.failures),
        "candidates_failed": len(result.candidate_failures),
        "candidates_total": counts["candidates"],
        "dropped_evidence": counts["dropped_evidence"],
        "action_file_new": counts["file_new"],
        "action_corroborate": counts["corroborate"],
        "action_enablement": counts["enablement"],
        "action_quarantine": counts["quarantine"],
        "action_none": counts["none"],
        "llm_calls": llm.calls,
        "cassette_hits": llm.cassette_hits,
        "failures": result.failures,
        "candidate_failures": result.candidate_failures,
    })
    result.alarms = record_run(result.summary, settings)
    tracer.event("run.finish", **{k: v for k, v in result.summary["rates"].items()},
                 alarms=[a.message for a in result.alarms])
    return result
