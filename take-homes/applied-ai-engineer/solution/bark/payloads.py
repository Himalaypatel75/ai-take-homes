"""Building the Jira ticket and the Slack notification.

Deterministic, on purpose. Once the model has classified the issue and the
evidence has been verified, turning that into a ticket body is templating —
and a template is auditable, cheap, and identical on every re-run, which is
also what keeps the payload digest stable for the idempotency ledger.

The bodies are written for the two people who actually read them:

  The engineer who picks up the ticket wants to know what breaks, for whom,
  how urgent, and where the claim came from — with a link back to the exact
  line of the transcript so they can read the surrounding context themselves
  rather than trusting a summary.

  The CSM who gets the Slack ping wants to know, in one glance, whether this
  is theirs, what was heard, and what they owe the customer. Corroborations
  matter to them too: "you are the third account on this" changes what they
  say on the next call.
"""

from __future__ import annotations

import re
from typing import Any

from .config import Settings
from .models import Candidate, DedupeVerdict, EvidenceRef, Transcript
from .priority import PriorityResult
from .sinks import idem_key
from .store import TrackedIssue

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def owner_slug(name: str) -> str:
    return _SLUG_RE.sub("-", (name or "unassigned").lower()).strip("-") or "unassigned"


def channel_for(owner: str, settings: Settings) -> str:
    return settings.slack_channel_template.format(owner=owner_slug(owner))


def _evidence_block(call_id: str, evidence: tuple[EvidenceRef, ...]) -> str:
    lines = []
    for ref in evidence:
        marker = "" if ref.match == "exact" else f"  _(approximate match, {ref.match_ratio:.2f})_"
        lines.append(f"> {ref.quote}\n> — {ref.speaker}, [{ref.link(call_id)}]({ref.link(call_id)}){marker}")
    return "\n\n".join(lines)


def _signal_lines(candidate: Candidate) -> str:
    s = candidate.signals
    rows = [
        f"- Blast radius: {s.affected_scope.replace('_', ' ')}"
        + (f" ({s.affected_count_stated} users named)" if s.affected_count_stated else ""),
        f"- Workaround: {'yes — ' + (s.workaround_note or 'see call') if s.workaround_available else 'none offered on the call'}",
        f"- Reproducible: {'yes' if s.reproducible else 'not established on the call'}",
    ]
    if s.data_integrity_or_reporting:
        rows.append("- **Data integrity**: wrong data is reaching a customer-facing report or decision")
    if s.security_or_compliance:
        rows.append("- **Security / compliance** exposure noted")
    if s.blocks_rollout_or_renewal:
        rows.append("- **Blocking** a rollout, audit or renewal")
    if s.cosmetic_only:
        rows.append("- Cosmetic only: no incorrect behaviour")
    if s.customer_urgency_words:
        rows.append("- Customer framed this as urgent (recorded; does not affect the computed priority)")
    return "\n".join(rows)


def build_jira_payload(
    *,
    issue: TrackedIssue,
    candidate: Candidate,
    transcript: Transcript,
    priority: PriorityResult,
    dedupe: DedupeVerdict,
    settings: Settings,
    run_id: str,
    pipeline_version: str,
) -> dict[str, Any]:
    ev = _evidence_block(transcript.call_id, candidate.evidence)
    primary = candidate.evidence[0] if candidate.evidence else None

    corroboration = ""
    if len(issue.sources) > 1:
        others = [s for s in issue.sources if s.get("call_id") != transcript.call_id]
        corroboration = (
            "\n## Also reported by\n"
            + "\n".join(
                f"- {s.get('account')} on [{s.get('call_id')}](transcripts/{s.get('call_id')}.md)"
                f" ({s.get('date', 'date unknown')})"
                for s in others
            )
            + "\n"
        )

    description = f"""\
## Problem
{candidate.problem}

## Reported by
{transcript.account} — {', '.join(p.name for p in transcript.participants if p.side == 'EXTERNAL') or 'customer'} \
on [{transcript.call_id}](transcripts/{transcript.call_id}.md) ({transcript.date}), \
call owner {transcript.owner}.

## What the customer said
{ev}

## Signals observed on the call
{_signal_lines(candidate)}

## Priority: {priority.priority} (rubric score {priority.score})
{chr(10).join('- ' + r for r in priority.reasons)}

Computed from the signals above by a fixed rubric, not by the model and not \
from the customer's framing. Re-rank freely — this is a first pass.
{corroboration}
## De-duplication
{dedupe.reason}
Checked against: {', '.join(f'{k} ({s:.2f})' for k, s in dedupe.considered) or 'no lexical matches'}.

---
_Drafted from a call recording by the BetterBark call-triage pipeline \
({pipeline_version}, run `{run_id}`) and approved by a human reviewer before \
filing. Suspected component: {candidate.suspected_component or 'unclassified'}. \
Extraction confidence {candidate.confidence:.2f}._
"""

    return {
        "project": settings.project_key,
        "type": issue.type,
        "summary": issue.summary,
        "description": description,
        "priority": priority.priority,
        "labels": sorted(
            {
                "source:customer-call",
                f"account:{owner_slug(transcript.account)}",
                f"component:{owner_slug(candidate.suspected_component) if candidate.suspected_component else 'unclassified'}",
            }
        ),
        "source": {
            "call_id": transcript.call_id,
            "account": transcript.account,
            "call_date": transcript.date,
            "call_owner": transcript.owner,
            "snippet": primary.quote if primary else "",
            "transcript_ref": primary.link(transcript.call_id) if primary else f"transcripts/{transcript.call_id}.md",
            "evidence_match": primary.match if primary else "none",
            "internal_issue_id": issue.issue_id,
            "run_id": run_id,
        },
        "idem_key": idem_key("jira", issue.issue_id),
    }


def build_slack_payload(
    *,
    action: str,
    transcript: Transcript,
    candidate: Candidate,
    settings: Settings,
    issue: TrackedIssue | None = None,
    priority: PriorityResult | None = None,
    target_key: str | None = None,
    target_summary: str = "",
    jira_key: str | None = None,
) -> dict[str, Any]:
    """One notification per (issue, call, action). The call owner is the
    BetterBark participant on that call, so the ping lands on the person who
    has the relationship and can follow up."""
    primary = candidate.evidence[0] if candidate.evidence else None
    quote = primary.quote if primary else candidate.title
    link = primary.link(transcript.call_id) if primary else f"transcripts/{transcript.call_id}.md"
    who = ", ".join(p.name for p in transcript.participants if p.side == "EXTERNAL") or "the customer"

    if action == "file-new":
        assert issue and priority
        headline = f":new: *{issue.type} filed from your call with {transcript.account}*"
        body = (
            f"*{issue.summary}*\n"
            f"Priority *{priority.priority}* · {jira_key or issue.issue_id} · raised by {who}\n\n"
            f"> {quote}\n_{link}_\n\n"
            f"Nothing is owed to the customer yet — this is tracked now. "
            f"Worth a line in your next note to them."
        )
        key_parts = [issue.issue_id, transcript.call_id, "file-new"]

    elif action == "corroborate":
        headline = f":repeat: *{transcript.account} hit a known issue on your call*"
        body = (
            f"*{target_summary or target_key}*\n"
            f"Already tracked as {target_key} — no new ticket opened, "
            f"{transcript.account} has been attached as another affected account.\n\n"
            f"> {quote}\n_{link}_\n\n"
            f"You can tell them it is known and they are counted."
        )
        key_parts = [target_key or "unknown", transcript.call_id, "corroborate"]

    elif action == "enablement":
        headline = f":white_check_mark: *{transcript.account} asked for something that already ships*"
        body = (
            f"*{target_summary or target_key}*\n"
            f"{target_key} is already shipped. No ticket needed — this is an enablement "
            f"follow-up, not a gap.\n\n"
            f"> {quote}\n_{link}_\n\n"
            f"Send them where to find it."
        )
        key_parts = [target_key or "unknown", transcript.call_id, "enablement"]

    else:  # quarantine
        headline = f":shield: *Held for review from your call with {transcript.account}*"
        body = (
            f"*{candidate.title}*\n"
            f"This call contained text addressed to automated systems. Nothing was filed "
            f"and no action was taken on it. Flagged so a human can look.\n\n"
            f"> {quote}\n_{link}_"
        )
        key_parts = [candidate.title, transcript.call_id, "quarantine"]

    return {
        "channel": channel_for(transcript.owner, settings),
        "text": f"{headline}\n{body}",
        "call_owner": transcript.owner,
        "call_id": transcript.call_id,
        "account": transcript.account,
        "action": action,
        "idem_key": idem_key("slack", *key_parts),
    }
