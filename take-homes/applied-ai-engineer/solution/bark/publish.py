"""Flushing approved decisions to the sinks.

Separate from the pipeline on purpose: the pipeline proposes, publishing
disposes, and only a human moves an item between the two. That separation is
also what makes the whole thing safe to run on a schedule — a cron job can
re-read every transcript every night and the worst it can do is add items to
a queue.

Every write goes through IdempotentSinks, so publishing twice is a no-op, and
a crash mid-publish is reconciled from the outbox on the next start.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .config import Settings
from .sinks import IdempotentSinks
from .store import Store


def publish(
    store: Store,
    settings: Settings,
    *,
    tracer: Any | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    sinks = IdempotentSinks(store, tracer=tracer, dry_run=dry_run)

    # Resolve anything a previous crash left in doubt before writing more.
    reconciled = sinks.reconcile()

    approved = [d for d in store.decisions.values() if d.get("review_status") == "approved"]
    approved.sort(key=lambda d: (d.get("call_id", ""), d.get("decision_id", "")))

    stats = {"jira_written": 0, "jira_skipped": 0, "slack_written": 0,
             "slack_skipped": 0, "errors": 0, "reconciled": reconciled}

    for rec in approved:
        try:
            if rec.get("action") == "quarantine":
                # Quarantined items never file. Approving one means "yes, tell
                # the call owner a human should look" — nothing more.
                if payload := rec.get("slack_payload"):
                    r = sinks.post_message(payload)
                    stats["slack_skipped" if r.skipped else "slack_written"] += 1
                rec["review_status"] = "published"
                rec["published_at"] = datetime.now(timezone.utc).isoformat()
                continue

            if payload := rec.get("jira_payload"):
                r = sinks.create_issue(payload)
                stats["jira_skipped" if r.skipped else "jira_written"] += 1
                if not r.skipped and (issue_id := rec.get("issue_id")):
                    if issue := store.issues.get(issue_id):
                        issue.jira_key = r.record.get("key")
                        issue.status = "filed"
                    # The Slack message names the real Jira key once we have it.
                    if slack := rec.get("slack_payload"):
                        slack["text"] = slack["text"].replace(
                            issue_id, r.record.get("key", issue_id))

            if payload := rec.get("slack_payload"):
                r = sinks.post_message(payload)
                stats["slack_skipped" if r.skipped else "slack_written"] += 1

            rec["review_status"] = "published"
            rec["published_at"] = datetime.now(timezone.utc).isoformat()

        except Exception as exc:  # noqa: BLE001 - one bad item must not block the rest
            stats["errors"] += 1
            rec["publish_error"] = f"{type(exc).__name__}: {exc}"
            if tracer:
                tracer.event("publish.failed", decision_id=rec.get("decision_id"),
                             error=str(exc)[:300], reason_code="publish_error")

    store.flush()
    stats["approved_seen"] = len(approved)
    return stats
