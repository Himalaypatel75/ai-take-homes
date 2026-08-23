"""De-duplication: cheap deterministic retrieval, then a narrow model judgement.

The requirement has two halves that pull in opposite directions:

  * Don't open a second ticket for a known problem.
  * Don't fold a *different* problem into an existing ticket because the words
    overlap. The dev set makes this explicit: an Azure AD redirect *loop* after
    a password change is NOT the tracked Okta *early session expiry* bug, even
    though both are "SSO login problems".

Collapsing wrongly is the more expensive error — a real bug disappears into
someone else's ticket and nobody ever looks at it again — so the design biases
toward filing when unsure, and says so in the reason.

Structure:

  Stage 1 (deterministic, free): IDF-weighted lexical retrieval over the known
  corpus. This is not trying to be right, only to be a good filter: it decides
  what the model is even asked about. Nothing is suppressed on a retrieval
  score alone.

  Stage 2 (model, narrow): for the top-K only, a same-or-different judgement
  with a forced reason. It never sees the whole corpus, so a wrong answer has
  bounded blast radius, and if retrieval finds nothing there is no model call
  at all.

The corpus is the union of `existing_issues.json` and everything this pipeline
has previously created. That union is what makes cross-call clustering work:
the ticket opened from call-006 is a known issue by the time call-012 is
processed, so the second account attaches to it as a corroborating source
instead of opening a twin.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import Settings
from .llm import LLMClient, LLMRequest
from .models import Candidate, DedupeVerdict

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words that carry no discriminating power in this domain: every issue is
# about a customer, a member, a report or the app.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "it", "its", "this",
    "that", "they", "them", "their", "we", "our", "us", "you", "your", "at",
    "by", "from", "as", "not", "no", "so", "up", "out", "when", "then", "than",
    "some", "all", "can", "will", "would", "should", "could", "do", "does",
    "did", "has", "have", "had", "there", "here", "about", "into", "after",
    "before", "customer", "customers", "user", "users", "member", "members",
    "issue", "issues", "problem", "problems", "app", "report", "reports",
    "betterbark", "account", "accounts",
}


@dataclass(frozen=True)
class KnownIssue:
    key: str
    type: str
    status: str
    summary: str
    description: str
    origin: str                      # "existing" | "pipeline"
    reported_by_accounts: tuple[str, ...] = ()

    @property
    def is_shipped(self) -> bool:
        return self.status.strip().lower() == "shipped"

    def text(self) -> str:
        return f"{self.summary} {self.description}"


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower())
            if t not in _STOPWORDS and len(t) > 2]


class IssueIndex:
    """Small IDF-weighted cosine index. Rebuilt per query batch; the corpus is
    a few dozen issues, so anything cleverer would be premature."""

    def __init__(self, issues: Iterable[KnownIssue]) -> None:
        self.issues: list[KnownIssue] = list(issues)
        self._doc_tokens = [Counter(tokenize(i.text())) for i in self.issues]
        n = max(1, len(self.issues))
        df: Counter[str] = Counter()
        for toks in self._doc_tokens:
            df.update(set(toks))
        self._idf = {t: math.log(1 + n / (1 + c)) for t, c in df.items()}
        self._default_idf = math.log(1 + n)
        self._norms = [self._norm(t) for t in self._doc_tokens]

    def _idf_of(self, token: str) -> float:
        return self._idf.get(token, self._default_idf)

    def _norm(self, toks: Counter[str]) -> float:
        return math.sqrt(sum((c * self._idf_of(t)) ** 2 for t, c in toks.items())) or 1.0

    def search(self, query: str, top_k: int) -> list[tuple[KnownIssue, float]]:
        q = Counter(tokenize(query))
        if not q:
            return []
        qnorm = self._norm(q)
        scored: list[tuple[KnownIssue, float]] = []
        for issue, toks, dnorm in zip(self.issues, self._doc_tokens, self._norms):
            shared = q.keys() & toks.keys()
            if not shared:
                continue
            dot = sum(q[t] * toks[t] * (self._idf_of(t) ** 2) for t in shared)
            scored.append((issue, dot / (qnorm * dnorm)))
        scored.sort(key=lambda x: (-x[1], x[0].key))
        return scored[:top_k]


def load_existing_issues(path: str | Path) -> list[KnownIssue]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        KnownIssue(
            key=d["key"],
            type=d.get("type", "Bug"),
            status=d.get("status", "Open"),
            summary=d.get("summary", ""),
            description=d.get("description", ""),
            origin="existing",
            reported_by_accounts=tuple(d.get("reported_by_accounts", []) or []),
        )
        for d in data
    ]


# ---------------------------------------------------------------------------
# Adjudication
# ---------------------------------------------------------------------------

ADJUDICATOR_SYSTEM = """\
You decide whether a newly reported customer issue is the SAME underlying \
problem as one of a small set of already-tracked issues.

Judge the underlying defect or request, not the vocabulary. Two reports match \
only if fixing the tracked issue would resolve the new report.

Treat these as DISTINCT even when they share a topic area:
- different trigger (a password change vs. a session simply ageing out)
- different failure mode (a redirect loop that traps the user vs. an early \
logout the user can recover from by logging back in)
- different platform, identity provider, or subsystem, unless the tracked \
issue is explicitly provider-agnostic
- a workaround request or follow-up ask, versus the defect itself

Treat as the SAME when a different customer describes the same defect in their \
own words, with the same trigger and the same failure mode.

The tracked issue's DESCRIPTION defines its scope, not just its title. If the \
description already names the thing the customer is asking for — including a \
remedy the tracked issue says customers have requested — then the new report \
is covered by that issue and is a duplicate. Do not file a separate ticket for \
the fix to a defect that is already tracked.

Filing a duplicate is a small cost: someone merges two tickets. Wrongly \
merging a distinct bug into an existing ticket is a large cost: the real bug \
is never fixed and nobody notices. When the evidence is genuinely balanced, \
answer "distinct" and say why you hesitated.

If the best match is a SHIPPED feature that already does what the customer is \
asking for, answer verdict="shipped" — the customer needs enablement, not a \
ticket.
"""

ADJUDICATOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["new", "duplicate", "shipped"]},
        "match_key": {"type": ["string", "null"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "match_key", "confidence", "reason"],
    "additionalProperties": False,
}


def _render_candidates(hits: list[tuple[KnownIssue, float]]) -> str:
    out = []
    for issue, score in hits:
        out.append(
            f"- key: {issue.key}\n"
            f"  type: {issue.type}\n"
            f"  status: {issue.status}\n"
            f"  summary: {issue.summary}\n"
            f"  description: {issue.description}\n"
            f"  lexical_score: {score:.3f}"
        )
    return "\n".join(out)


class Deduplicator:
    def __init__(self, settings: Settings, llm: LLMClient, tracer: Any | None = None) -> None:
        self.settings = settings
        self.llm = llm
        self.tracer = tracer

    def resolve(self, candidate: Candidate, corpus: list[KnownIssue]) -> DedupeVerdict:
        index = IssueIndex(corpus)
        query = f"{candidate.title} {candidate.problem} {' '.join(candidate.raw_quotes)}"
        hits = index.search(query, self.settings.dedupe_top_k)
        considered = tuple((i.key, round(s, 4)) for i, s in hits)

        viable = [(i, s) for i, s in hits if s >= self.settings.dedupe_retrieval_floor]
        if not viable:
            # No model call: retrieval found nothing worth arguing about.
            return DedupeVerdict(
                verdict="new",
                match_key=None,
                confidence=1.0,
                reason="no tracked issue shares meaningful vocabulary with this report",
                considered=considered,
                adjudicated=False,
            )

        user = (
            "## New report\n"
            f"type: {candidate.issue_type}\n"
            f"title: {candidate.title}\n"
            f"problem: {candidate.problem}\n"
            "customer's own words:\n"
            + "\n".join(f'  "{q}"' for q in candidate.raw_quotes)
            + "\n\n## Already-tracked issues to compare against\n"
            + _render_candidates(viable)
            + "\n\nDecide: is the new report the same underlying problem as one of these?"
        )
        resp = self.llm.complete_json(
            LLMRequest(
                system=ADJUDICATOR_SYSTEM,
                user=user,
                schema=ADJUDICATOR_SCHEMA,
                purpose="dedupe",
                max_tokens=1500,
            )
        )
        d = resp.data
        verdict = str(d.get("verdict", "new"))
        match_key = d.get("match_key") or None
        confidence = float(d.get("confidence", 0.0) or 0.0)
        reason = str(d.get("reason", ""))

        valid_keys = {i.key for i, _ in viable}
        if verdict in {"duplicate", "shipped"}:
            if match_key not in valid_keys:
                # The adjudicator named something it was not shown. Do not guess
                # which one it meant — fall back to filing, which is recoverable.
                return DedupeVerdict(
                    verdict="new", match_key=None, confidence=0.0,
                    reason=f"adjudicator returned unknown key {match_key!r}; filing rather than guessing",
                    considered=considered, adjudicated=True,
                )
            if confidence < self.settings.dedupe_min_confidence:
                # Under-confident merge => file it and let the human merge.
                return DedupeVerdict(
                    verdict="new", match_key=None, confidence=confidence,
                    reason=(
                        f"possible duplicate of {match_key} but confidence "
                        f"{confidence:.2f} < {self.settings.dedupe_min_confidence:.2f}; "
                        f"filing for human merge. Adjudicator said: {reason}"
                    ),
                    considered=considered, adjudicated=True,
                )

        return DedupeVerdict(
            verdict=verdict if verdict in {"new", "duplicate", "shipped"} else "new",
            match_key=match_key,
            confidence=confidence,
            reason=reason,
            considered=considered,
            adjudicated=True,
        )
