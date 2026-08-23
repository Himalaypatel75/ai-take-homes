"""Shared test helpers: fake providers and fixture builders.

Everything here exists so the deterministic core can be tested without a
model. The pipeline's correctness properties — evidence verification, dedup
gating, priority arithmetic, idempotency, partial-failure isolation — are all
properties of code, and code is what these tests exercise. Model *quality* is
measured separately, by the eval.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from bark.config import Settings
from bark.llm.base import LLMClient, LLMRequest
from bark.models import Candidate, Participant, Signals, Transcript, Utterance


class ScriptedProvider:
    """Returns canned JSON keyed by purpose, or raises to simulate failure."""

    name = "scripted"

    def __init__(self, responses: dict[str, Any] | None = None,
                 raise_for: set[str] | None = None) -> None:
        self.responses = responses or {}
        self.raise_for = raise_for or set()
        self.seen: list[LLMRequest] = []

    def invoke(self, req: LLMRequest, model: str) -> tuple[str, dict[str, Any]]:
        self.seen.append(req)
        if req.purpose in self.raise_for:
            raise RuntimeError(f"simulated {req.purpose} failure")
        payload = self.responses.get(req.purpose)
        if callable(payload):
            payload = payload(req)
        if payload is None:
            raise AssertionError(f"no scripted response for purpose={req.purpose}")
        return json.dumps(payload), {"input_tokens": 1, "output_tokens": 1}


def scripted_client(settings: Settings, **kwargs) -> LLMClient:
    client = LLMClient(ScriptedProvider(**kwargs), settings)
    # Cassettes would shadow the scripted responses; point at an empty dir.
    client.cassette_dir = Path(tempfile.mkdtemp()) / "none"
    return client


def temp_settings(tmpdir: str, **overrides) -> Settings:
    s = Settings()
    s.state_dir = Path(tmpdir) / "state"
    s.logs_dir = Path(tmpdir) / "logs"
    s.cassette_dir = Path(tmpdir) / "cassettes"
    for k, v in overrides.items():
        setattr(s, k, v)
    s.ensure_dirs()
    return s


def make_transcript(
    call_id: str = "call-999",
    lines: list[tuple[str, str, str]] | None = None,
    account: str = "Test Corp",
) -> Transcript:
    """lines = [(side, speaker, text), ...]"""
    lines = lines or [
        ("INTERNAL", "Sam", "How's it going?"),
        ("EXTERNAL", "Dana", "The export button returns a 500 error every single time we click it."),
    ]
    utterances = tuple(
        Utterance(idx=i, line_no=i + 5, side=side, speaker=speaker, text=text)  # type: ignore[arg-type]
        for i, (side, speaker, text) in enumerate(lines)
    )
    return Transcript(
        call_id=call_id,
        path=f"/fake/{call_id}.md",
        account=account,
        call_type="Check-in",
        date="2026-06-20",
        participants=(
            Participant("EXTERNAL", "Dana", "Ops Manager", account),
            Participant("INTERNAL", "Sam", "CSM", "BetterBark"),
        ),
        utterances=utterances,
        content_sha256="deadbeef" * 8,
    )


def make_candidate(
    call_id: str = "call-999",
    title: str = "Export button returns a 500",
    quotes: tuple[str, ...] = ("The export button returns a 500 error every single time we click it.",),
    disposition: str = "genuine",
    confidence: float = 0.9,
    **signal_kwargs,
) -> Candidate:
    return Candidate(
        call_id=call_id,
        kind="bug",
        title=title,
        problem="Clicking export fails with a server error.",
        disposition=disposition,
        disposition_reason="clear first-hand defect",
        raw_quotes=quotes,
        signals=Signals(**signal_kwargs),
        suspected_component="exports",
        confidence=confidence,
    )


class RecordingStub:
    """Stands in for the provided naive stubs: appends, never de-duplicates.

    Deliberately mirrors the real stubs' behaviour, so tests that prove
    idempotency are proving it against something that genuinely would
    double-write.
    """

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def create_issue(self, payload: dict[str, Any]) -> dict[str, Any]:
        rec = {"key": f"PROJ-{1000 + len(self.records) + 1}", **payload}
        self.records.append(rec)
        return rec

    def post_message(self, payload: dict[str, Any]) -> dict[str, Any]:
        rec = {"ts": f"t{len(self.records)}", **payload}
        self.records.append(rec)
        return rec
