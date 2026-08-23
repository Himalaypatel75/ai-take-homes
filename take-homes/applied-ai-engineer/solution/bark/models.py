"""Core domain types.

Everything the pipeline passes between stages is one of these. They are frozen
dataclasses so a stage cannot mutate its input out from under a later stage,
and so identity/hashing is well defined for the idempotency layer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

Side = Literal["EXTERNAL", "INTERNAL"]
IssueType = Literal["Bug", "Feature"]

# What the pipeline decided to do about one candidate issue.
Action = Literal[
    "file-new",      # genuine, new -> draft a ticket
    "corroborate",   # genuine, but already tracked -> attach a source to the existing issue
    "enablement",    # asked for something that already shipped -> CSM points them at it
    "none",          # not a genuine, actionable, external product issue
    "quarantine",    # looks like injected instruction content -> never files, human sees it
]


# --------------------------------------------------------------------------
# Transcript
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Utterance:
    idx: int          # 0-based position in the conversation
    line_no: int      # 1-based line number in the source .md (for deep links)
    side: Side
    speaker: str
    text: str


@dataclass(frozen=True)
class Participant:
    side: Side
    name: str
    title: str
    org: str


@dataclass(frozen=True)
class Transcript:
    call_id: str
    path: str
    account: str
    call_type: str
    date: str
    participants: tuple[Participant, ...]
    utterances: tuple[Utterance, ...]
    content_sha256: str

    @property
    def has_external(self) -> bool:
        return any(u.side == "EXTERNAL" for u in self.utterances)

    @property
    def owner(self) -> str:
        """The BetterBark-side person on the call: who gets the Slack ping."""
        for p in self.participants:
            if p.side == "INTERNAL":
                return p.name
        return "unassigned"

    def external_text(self) -> str:
        return "\n".join(u.text for u in self.utterances if u.side == "EXTERNAL")

    def render_for_model(self) -> str:
        """Numbered rendering handed to the model, so it can cite positions."""
        return "\n".join(
            f"[{u.idx}] [{u.side}] {u.speaker}: {u.text}" for u in self.utterances
        )


# --------------------------------------------------------------------------
# Model output (candidate issues)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Signals:
    """Factual observations the model extracts. Code — not the model — turns
    these into a priority. See bark/priority.py for why."""
    affected_scope: str = "single_user"
    affected_count_stated: int | None = None
    workaround_available: bool = False
    workaround_note: str | None = None
    data_integrity_or_reporting: bool = False
    security_or_compliance: bool = False
    blocks_rollout_or_renewal: bool = False
    customer_urgency_words: bool = False   # recorded, deliberately NOT scored
    reproducible: bool = False
    first_hand: bool = True
    cosmetic_only: bool = False   # wording, styling, layout: no behaviour is wrong

    @staticmethod
    def from_dict(d: dict[str, Any] | None) -> "Signals":
        d = d or {}
        allowed = {f for f in Signals.__dataclass_fields__}
        return Signals(**{k: v for k, v in d.items() if k in allowed})


@dataclass(frozen=True)
class EvidenceRef:
    """A verbatim quote, resolved back to a specific line of the transcript."""
    quote: str
    utterance_idx: int
    line_no: int
    speaker: str
    match: Literal["exact", "fuzzy"]
    match_ratio: float

    def link(self, call_id: str) -> str:
        return f"transcripts/{call_id}.md#L{self.line_no}"


@dataclass(frozen=True)
class Candidate:
    """One potential issue the model surfaced from one call."""
    call_id: str
    kind: str                      # "bug" | "feature"
    title: str
    problem: str
    disposition: str               # genuine | retracted | user_error | hearsay | ...
    disposition_reason: str
    raw_quotes: tuple[str, ...] = ()
    signals: Signals = field(default_factory=Signals)
    suspected_component: str = ""
    confidence: float = 0.0

    # filled in by later deterministic stages
    evidence: tuple[EvidenceRef, ...] = ()
    flags: tuple[str, ...] = ()

    @property
    def issue_type(self) -> IssueType:
        return "Feature" if self.kind.lower().startswith("feat") else "Bug"

    def with_flags(self, *new: str) -> "Candidate":
        return replace(self, flags=tuple(dict.fromkeys(self.flags + new)))


@dataclass(frozen=True)
class Extraction:
    """Everything the model said about one call."""
    call_id: str
    candidates: tuple[Candidate, ...]
    call_summary: str
    injection_observed: bool
    injection_note: str | None
    model: str
    cache_hit: bool = False
    usage: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Decisions and review
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class DedupeVerdict:
    verdict: Literal["new", "duplicate", "shipped"]
    match_key: str | None
    confidence: float
    reason: str
    considered: tuple[tuple[str, float], ...] = ()   # (key, retrieval score)
    adjudicated: bool = False                        # did the model weigh in?


@dataclass(frozen=True)
class Decision:
    """The pipeline's proposal for one candidate. Nothing here has been written
    anywhere: a Decision is a *proposal* awaiting human approval."""
    decision_id: str
    call_id: str
    account: str
    owner: str
    action: Action
    candidate: Candidate
    dedupe: DedupeVerdict
    priority: str = "P4"
    priority_score: int = 0
    priority_reasons: tuple[str, ...] = ()
    issue_id: str | None = None          # our stable internal id, e.g. BB-0007
    target_key: str | None = None        # existing issue for corroborate/enablement
    jira_payload: dict[str, Any] | None = None
    slack_payload: dict[str, Any] | None = None
    review_required: bool = True
    auto_approvable: bool = False
    notes: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=str))


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, no incidental whitespace. Used anywhere a
    hash has to be reproducible across runs and machines."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
