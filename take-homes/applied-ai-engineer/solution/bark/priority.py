"""Severity / priority: arithmetic, not vibes.

The model is good at reading a conversation and answering factual questions
about it ("did the customer say there's a workaround?"). It is unreliable, and
unauditable, at turning those facts into a number — it drifts between runs and
it over-weights how loudly the customer complained.

So the split is: the model supplies `Signals` (observations), and this module
turns them into a priority with a fixed rubric. Same signals in, same priority
out, every time, and a reviewer can see the arithmetic.

Two rules are load-bearing enough to name:

  URGENCY IS NOT PRIORITY. `customer_urgency_words` is captured and displayed
  but contributes zero to the score. A customer calling a footer typo
  "critical" does not make it critical; a customer shrugging about a data
  integrity bug does not make it minor. This is exactly the trap in the dev
  set's call-008, where the typo must not land as P0.

  NO AUTOMATED P0. P0 means someone gets paged. A month-old recording is not
  a pager, and by the time this pipeline reads the call the incident is either
  over or already known. The rubric tops out at P1 and the review UI offers
  escalation as a human action.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Signals

MAX_AUTOMATED_PRIORITY = "P1"

_SCOPE_POINTS = {
    "multi_account_unknown": 3,
    "whole_account": 2,
    "team": 1,
    "single_user": 0,
}


@dataclass(frozen=True)
class PriorityResult:
    priority: str
    score: int
    reasons: tuple[str, ...]


def score_signals(signals: Signals, issue_type: str = "Bug") -> PriorityResult:
    score = 0
    reasons: list[str] = []

    def add(points: int, why: str) -> None:
        nonlocal score
        score += points
        reasons.append(f"{points:+d} {why}")

    if signals.data_integrity_or_reporting:
        add(3, "wrong data reaching a customer report or decision")
    if signals.security_or_compliance:
        add(3, "security, privacy or compliance exposure")
    if signals.blocks_rollout_or_renewal:
        add(2, "blocking a rollout, audit or renewal")

    scope_pts = _SCOPE_POINTS.get(signals.affected_scope, 0)
    if scope_pts:
        add(scope_pts, f"blast radius: {signals.affected_scope.replace('_', ' ')}")

    if not signals.workaround_available:
        add(2, "no workaround available")
    else:
        reasons.append(f"+0 workaround exists ({signals.workaround_note or 'per the call'})")

    if signals.reproducible:
        add(1, "reproducible on demand")
    if (signals.affected_count_stated or 0) >= 25:
        add(1, f"{signals.affected_count_stated} users named on the call")

    # Cosmetic issues are capped regardless of blast radius. A typo in every
    # outbound email is wide, but width does not make wording urgent; the
    # correct home for it is the lowest bucket or a batched cosmetic sweep.
    if signals.cosmetic_only and not (
        signals.data_integrity_or_reporting or signals.security_or_compliance
    ):
        score = 0
        reasons.append("cap: cosmetic only, floored to lowest priority")

    if issue_type == "Feature":
        # Feature requests are demand signal, not breakage. They compete for
        # roadmap slots, not for on-call attention.
        score = min(score, 5)
        reasons.append("cap: feature request, ranked as demand not breakage")

    # Recorded for the reviewer, deliberately worth nothing.
    if signals.customer_urgency_words:
        reasons.append("+0 customer used urgent language (recorded, not scored)")
    if not signals.first_hand:
        reasons.append("+0 secondhand report (see disposition gate)")

    if score >= 8:
        priority = "P1"
    elif score >= 5:
        priority = "P2"
    elif score >= 2:
        priority = "P3"
    else:
        priority = "P4"

    return PriorityResult(priority=priority, score=score, reasons=tuple(reasons))
