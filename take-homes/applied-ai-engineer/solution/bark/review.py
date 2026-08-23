"""The human gate.

Nothing reaches Jira or Slack without a person saying yes. The design question here
is not "should there be a gate" — the brief mandates one — it is *how to make
the gate fast enough that it actually gets used*. A review queue that takes an
hour gets rubber-stamped, and a rubber-stamped gate is worse than no gate
because it launders the automation's mistakes through a human name.

So each item is built to be decidable in about ten seconds:

  * the proposed action first, in plain words
  * the customer's actual sentence, with a line-level link to the transcript
  * the one thing most likely to be wrong (the dedup call), shown next to what
    it was compared against
  * the priority arithmetic, not just the letter
  * anything that makes this item unusual, called out as a risk flag

Items are ordered risk-first: quarantines and low-confidence calls at the top,
routine high-confidence ones at the bottom where they can be swept with
`approve --auto`. The reviewer's attention goes where it is worth something.

`approve --auto` is a bulk action over items the pipeline marked
`auto_approvable`, never an automatic write. A human still runs it.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .store import Store

_ACTION_LABEL = {
    "file-new": "FILE NEW TICKET",
    "corroborate": "ATTACH TO EXISTING",
    "enablement": "NO TICKET — ALREADY SHIPPED",
    "quarantine": "HELD — INSTRUCTION-LIKE CONTENT",
}

# Risk-first: the reviewer sees what needs a brain before what needs a click.
_ORDER = {"quarantine": 0, "file-new": 1, "corroborate": 2, "enablement": 3}


def risk_flags(item: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    cand = item.get("candidate", {})
    dd = item.get("dedupe", {})

    for f in cand.get("flags", []) or []:
        if f.startswith("injection:"):
            flags.append("contains instruction-like text")
        if f == "evidence:fuzzy_match":
            flags.append("quote is an approximate match, not verbatim")

    if (cand.get("confidence") or 0) < 0.6:
        flags.append(f"low extraction confidence ({cand.get('confidence', 0):.2f})")

    if item.get("action") == "file-new" and dd.get("considered"):
        top = max((s for _, s in dd["considered"]), default=0)
        if top >= 0.25:
            flags.append(f"lexically close to an existing issue ({top:.2f}) but judged distinct")
    if item.get("action") == "corroborate" and (dd.get("confidence") or 0) < 0.8:
        flags.append(f"merge confidence only {dd.get('confidence', 0):.2f}")
    if item.get("priority") == "P1":
        flags.append("P1 — confirm the blast radius before filing")
    return flags


def _uniq(seq: list[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def sort_key(item: dict[str, Any]) -> tuple:
    return (
        _ORDER.get(item.get("action", ""), 9),
        -len(risk_flags(item)),
        -(item.get("candidate", {}).get("confidence") or 0),
        item.get("call_id", ""),
    )


def pending(store: Store) -> list[dict[str, Any]]:
    return sorted(store.pending_decisions(), key=sort_key)


# ---------------------------------------------------------------------------
# Terminal rendering
# ---------------------------------------------------------------------------

def render_text(items: list[dict[str, Any]], *, verbose: bool = False) -> str:
    if not items:
        return "Review queue is empty — nothing is waiting on a human.\n"

    out: list[str] = []
    out.append(f"{len(items)} item(s) awaiting review\n")
    auto = sum(1 for i in items if i.get("auto_approvable"))
    out.append(f"{auto} marked low-risk (sweep with `bark approve --auto`), "
               f"{len(items) - auto} need a real look.\n")

    for item in items:
        cand = item.get("candidate", {})
        dd = item.get("dedupe", {})
        ev = (cand.get("evidence") or [{}])[0]
        flags = _uniq(risk_flags(item))

        out.append("─" * 78)
        header = f"[{item['decision_id']}]  {_ACTION_LABEL.get(item['action'], item['action'])}"
        if item.get("action") == "file-new":
            header += f"   {item.get('priority')} ({cand.get('kind', '').title()})"
        out.append(header)
        out.append(f"{item.get('account')} · {item.get('call_id')} · call owner {item.get('owner')}")
        out.append("")
        out.append(f"  {cand.get('title', '')}")
        out.append("")
        if quote := ev.get("quote"):
            out.append(f'  Customer said: "{quote}"')
            out.append(f"                 {ev.get('speaker', '')} · transcripts/{item['call_id']}.md#L{ev.get('line_no')}")
            out.append("")

        if item["action"] == "file-new":
            out.append(f"  Priority {item.get('priority')} (score {item.get('priority_score')}):")
            for r in item.get("priority_reasons", [])[:4]:
                out.append(f"    {r}")
            out.append(f"  Dedup: {dd.get('reason', '')[:150]}")
        elif item["action"] in {"corroborate", "enablement"}:
            out.append(f"  Target: {item.get('target_key')}")
            out.append(f"  Why: {dd.get('reason', '')[:200]}")
        else:
            for n in item.get("notes", []):
                out.append(f"  {n}")

        if flags:
            out.append("")
            for f in flags:
                out.append(f"  ! {f}")

        if verbose:
            out.append("")
            out.append("  --- Jira payload ---")
            out.append(json.dumps(item.get("jira_payload"), indent=2)[:2000])
            out.append("  --- Slack payload ---")
            out.append(json.dumps(item.get("slack_payload"), indent=2)[:1200])
        out.append("")

    out.append("─" * 78)
    out.append("bark approve <id> [<id> ...]   bark approve --auto   bark reject <id> --reason '...'")
    out.append("bark publish                   (writes approved items to the Jira/Slack stubs)")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# HTML console
# ---------------------------------------------------------------------------

def render_html(items: list[dict[str, Any]], path: Path) -> Path:
    def esc(x: Any) -> str:
        return html.escape(str(x if x is not None else ""))

    rows = []
    for item in items:
        cand = item.get("candidate", {})
        dd = item.get("dedupe", {})
        ev = (cand.get("evidence") or [{}])[0]
        flags = _uniq(risk_flags(item))
        badge = item["action"].replace("-", "")
        rows.append(f"""
    <article class="card {esc(badge)}">
      <header>
        <span class="pill {esc(badge)}">{esc(_ACTION_LABEL.get(item['action'], item['action']))}</span>
        {"<span class='pri'>" + esc(item.get('priority')) + "</span>" if item['action'] == 'file-new' else ""}
        <span class="meta">{esc(item.get('account'))} · {esc(item.get('call_id'))} · owner {esc(item.get('owner'))}</span>
      </header>
      <h3>{esc(cand.get('title'))}</h3>
      <blockquote>{esc(ev.get('quote'))}
        <cite>{esc(ev.get('speaker'))} — transcripts/{esc(item.get('call_id'))}.md#L{esc(ev.get('line_no'))}</cite>
      </blockquote>
      <p class="why">{esc(dd.get('reason'))}</p>
      {"<ul class='flags'>" + "".join(f"<li>{esc(f)}</li>" for f in flags) + "</ul>" if flags else ""}
      <footer><code>bark approve {esc(item['decision_id'])}</code>
      &nbsp;<code>bark reject {esc(item['decision_id'])} --reason '…'</code></footer>
    </article>""")

    doc = f"""<!doctype html><meta charset="utf-8">
<title>BetterBark call triage — review queue</title>
<style>
:root {{ color-scheme: light dark; --bg:#fff; --fg:#16181d; --mut:#5b6270; --line:#e3e6ec; --card:#fff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14161a; --fg:#e8eaee; --mut:#9aa2b1; --line:#2a2e37; --card:#1b1e24; }} }}
body {{ font:15px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  background:var(--bg); color:var(--fg); margin:0; padding:2rem 1rem; }}
main {{ max-width:52rem; margin:0 auto; }}
h1 {{ font-size:1.35rem; margin:0 0 .25rem; }}
.sub {{ color:var(--mut); margin:0 0 1.75rem; }}
.card {{ background:var(--card); border:1px solid var(--line); border-left:4px solid var(--mut);
  border-radius:9px; padding:1rem 1.15rem; margin:0 0 1rem; }}
.card.filenew {{ border-left-color:#2f6fed; }} .card.corroborate {{ border-left-color:#8a63d2; }}
.card.enablement {{ border-left-color:#1f9d6b; }} .card.quarantine {{ border-left-color:#d1483a; }}
header {{ display:flex; gap:.6rem; align-items:center; flex-wrap:wrap; margin-bottom:.5rem; }}
.pill {{ font-size:.68rem; letter-spacing:.06em; font-weight:650; padding:.2rem .5rem;
  border-radius:99px; background:#eef2fb; color:#2f6fed; }}
.pill.corroborate {{ background:#f2edfb; color:#7a52c8; }} .pill.enablement {{ background:#e9f7f1; color:#16805a; }}
.pill.quarantine {{ background:#fdecea; color:#c03b2c; }}
@media (prefers-color-scheme: dark) {{ .pill {{ background:#1e2a44; }} .pill.corroborate {{ background:#2a2140; }}
  .pill.enablement {{ background:#122a22; }} .pill.quarantine {{ background:#3a1e1a; }} }}
.pri {{ font-weight:700; font-size:.8rem; }}
.meta {{ color:var(--mut); font-size:.82rem; margin-left:auto; }}
h3 {{ font-size:1rem; margin:.15rem 0 .6rem; }}
blockquote {{ margin:0 0 .6rem; padding:.6rem .85rem; border-left:3px solid var(--line);
  background:color-mix(in srgb, var(--fg) 4%, transparent); border-radius:0 6px 6px 0; }}
cite {{ display:block; margin-top:.35rem; font-size:.78rem; color:var(--mut); font-style:normal; }}
.why {{ color:var(--mut); font-size:.87rem; margin:.4rem 0; }}
.flags {{ margin:.5rem 0; padding-left:1.1rem; color:#b4562f; font-size:.85rem; }}
footer {{ margin-top:.7rem; padding-top:.6rem; border-top:1px solid var(--line); font-size:.8rem; }}
code {{ background:color-mix(in srgb, var(--fg) 7%, transparent); padding:.15rem .4rem; border-radius:4px; }}
</style>
<main>
<h1>Review queue</h1>
<p class="sub">{len(items)} item(s) awaiting a human. Nothing here has been written to Jira or Slack.
Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.</p>
{''.join(rows) if rows else '<p>Nothing pending.</p>'}
</main>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def approve(store: Store, ids: list[str], *, who: str, auto: bool = False) -> list[str]:
    changed = []
    targets = (
        [d["decision_id"] for d in store.pending_decisions() if d.get("auto_approvable")]
        if auto else ids
    )
    for did in targets:
        rec = store.decisions.get(did)
        if not rec or rec.get("review_status") != "pending":
            continue
        rec["review_status"] = "approved"
        rec["reviewed_by"] = who
        rec["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        changed.append(did)
    store.flush()
    return changed


def reject(store: Store, ids: list[str], *, who: str, reason: str) -> list[str]:
    changed = []
    for did in ids:
        rec = store.decisions.get(did)
        if not rec or rec.get("review_status") != "pending":
            continue
        rec["review_status"] = "rejected"
        rec["reviewed_by"] = who
        rec["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        rec["review_note"] = reason
        # A rejected proposal must not resurrect its issue on the next run.
        if iid := rec.get("issue_id"):
            if issue := store.issues.get(iid):
                issue.status = "rejected"
        changed.append(did)
    store.flush()
    return changed
