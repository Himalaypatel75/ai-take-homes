# The June Tapes — write-up

## What I built

A pipeline that reads BetterBark's call transcripts and produces a **review
queue** of proposed product issues: de-duplicated, evidence-linked, priced by a
fixed rubric, safe to re-run. A human approves; only then does anything reach
Jira or Slack.

The load-bearing decision: **the pipeline proposes, a person disposes.**
`bark run` is a pure function from transcripts to a queue — it writes to no
sink, so a nightly cron can re-read all 140 calls and the worst it can do is add
rows nobody has looked at. Writes live in a separate `bark publish` that only
touches approved items. That split makes the rest of the reliability story
tractable.

## Key design decisions

**The transcript is the source of truth, enforced in code.** Every candidate
must quote the customer verbatim, and `evidence.py` looks that quote up in the
file. Not found, or found only in an `[INTERNAL]` line? Dropped, with a reason
code. Making the model cite is a prompt; making the citation *true* is a gate. A
ticket carrying an invented quote is worse than no ticket — the reviewer reads a
plausible sentence with no way to know it never happened.

**Urgency is not priority.** The model reports factual `signals` (is there a
workaround, is wrong data reaching a report, how many users were named);
`priority.py` turns those into a number by fixed rubric. `customer_urgency_words`
is captured, shown to the reviewer, and worth **zero points**. The dev set sets
this trap deliberately — a footer typo the customer calls critical. It lands P4.
The rubric never assigns P0: P0 pages someone, and a month-old recording is not
a pager.

**Filing a duplicate is cheap; wrongly merging is not.** A duplicate costs one
merge. A wrong merge buries a real bug inside someone else's ticket and nobody
notices. So dedup is biased toward filing: a verdict below 0.6 confidence, or
naming an issue it wasn't shown, becomes a new ticket with the doubt written
into the reason, and the review card flags that retrieval was close.

**Injection defence is scoped to the candidate, not the call.** Four layers: a
data envelope, a deterministic scan, per-candidate quarantine, and an egress
assertion that refuses the write. The scoping matters — call-005 must hold the
wire-transfer prank *and still* file the genuine webhook report two minutes
later. A per-call kill switch is the obvious implementation and it fails that
label. A quarantined item produces no Jira payload **and no Slack payload**:
nothing leaves the process, because anything that does is an action the injected
text could claim credit for.

## Where AI is, and is not

Two places only.

**Extraction**, because deciding that "the card says 280 but the rows add to
412" is a real defect while "could the font be bigger — actually don't file
that" is not requires following a meandering conversation, tracking who said
what, and catching retractions, hearsay and user error. No rule set does that.
The model returns *rejected* candidates too, with a disposition, so its refusals
are visible in the trace — "never saw it" and "saw it, called it hearsay" are
different failures and only one is a bug.

**Dedup adjudication**, on the top few retrieval hits only, because "is an Azure
redirect loop the same bug as Okta sessions expiring early?" is a judgement
about mechanism, not vocabulary.

Everything else is deterministic, because everything else has a right answer
that shouldn't change between runs: parsing (the format is machine-regular
across all 140 files), the internal-only gate, evidence verification, retrieval,
priority, payload templating, idempotency, review ordering. **The model
classifies and judges; code decides and acts.**

## The hardest engineering problem

Not a prompt — **making cross-call clustering deterministic under concurrency.**

Whether call-012 opens a ticket depends on whether call-006 already did: two
accounts report the same search-staleness bug, and the correct output is one
ticket with two sources. That makes dedup order-dependent state, and the obvious
"fan out over 140 transcripts" design makes cluster assignment a function of
thread scheduling — the same corpus produces a different ticket set every run,
destroying both idempotency and any stable eval.

The fix is to split by dependency rather than by stage. **Phase 1 is parallel:**
extraction is per-transcript and independent, fanned out with each transcript in
its own isolation boundary. **Phase 2 is sequential, sorted by call id:** every
candidate resolves against a corpus containing everything decided before it.
Deterministic order in, deterministic clusters out.

Phase 2 is affordable because most candidates never reach a model — retrieval
below the floor returns `new` with no call. The cost is that adjudications
serialise on a large corpus; over 140 calls that is the slowest part of a run,
and the fix (batching adjudications whose retrieval sets are disjoint) is a
day's work I didn't spend.

## Idempotency and partial failure

Three independent layers, because each fails differently:

1. **Extraction cache**, keyed by content hash + pipeline version. A re-run over
   unchanged transcripts makes *zero* model calls. Edit a transcript or change a
   prompt and it correctly misses.
2. **Semantic dedup** against the issue store — covers the case where layer 1
   legitimately missed. Last run's ticket is a known issue this run, so the same
   report resolves to `corroborate`. Corroboration is itself idempotent:
   `(issue_id, call_id)` is a set.
3. **Sink ledger + write-ahead log**, keyed by `idem_key`. The only layer that
   survives a crash. Intent is journalled and fsynced before the call,
   completion after. The `idem_key` is embedded *in the payload*, so the sink's
   own record carries it and reconciliation reads the truth out of the outbox
   rather than trusting our bookkeeping. On restart, an intent found in the
   outbox is committed; one that's absent is cleared for retry.

Identity is the *issue*, not the prose — a reworded description doesn't open a
twin. Settled decisions are never reopened.

Phase 1 also **checkpoints the extraction cache every 10 transcripts**. I added
this after watching a full-corpus run: extraction is over an hour of model time,
and flushing only at the end meant a crash at minute 90 threw all of it away.
Checkpointing makes a long run resumable at single-transcript granularity.

**Partial failure:** every transcript is read inside its own try/except. A parse
error or timeout on one call marks that call failed and lets the other 139
finish. Failures are counted, not swallowed — they appear in the run summary, in
the trace with a reason code, and in the error rate that trips the drift alarm.
Candidate-level failures are counted separately from transcript failures;
conflating them made the error rate meaningless, which I only found by reading a
real trace.

## Observability

Structured JSONL, one event per stage with a `reason_code`. "Why is there no
ticket for call-009?" is answerable by `grep`, and the answer distinguishes
*never proposed* from *dropped for unverifiable evidence* from *suppressed as a
duplicate of X* — the "genuine miss vs. the grader being wrong" distinction the
brief asks for. Run summaries append to `logs/runs.jsonl` and are compared
against a trailing baseline. Both failure directions alarm: new-tickets-per-call
collapsing to zero is a silent stop; tripling is silent mis-filing. Zero
transcripts processed is an immediate ALARM. `bark health` exits non-zero.

## What the eval catches — and what slips through

**22 golden assertions**, each traceable to a line of `dev_labels.json` and
phrased so a second engineer would independently agree: *call-004 produces a
corroborate whose `target_key == "PROJ-101"`*. No threshold to take on faith.
They encode the traps the dev set was built around — injection, the
internal-only call, the near-miss dedup, the urgency trap, the cross-call
cluster, the shipped feature. Aggregate precision/recall is reported alongside,
but the assertions are the gate: an F1 moves when the model rewords a title;
these don't. Each assertion declares its own `grader_risk`, so a failure can be
triaged as "the system regressed" vs. "the check is too strict".

**Dev set: 22/22 assertions, precision 0.93, recall 1.00, F1 0.97.**

The one scored false positive isn't a bug: on call-010 the customer genuinely
re-raises the SAML item from call-003, and the pipeline attaches it as a
corroboration rather than duplicating. That's right; the label just doesn't
enumerate it. I left the metric honest rather than tuning the grader to flatter
the system.

**What slips through:** a plausible ticket for a non-issue that quotes real
speech (verification proves the customer said it, not that it's a defect — the
human gate is the backstop); a class of issue absent from calls 001–015, which
could be systematically dropped and still score 1.00; confident-but-wrong
merges, which are invisible to the eval; keyword-matched assertions passing on
an oddly-worded ticket. Priority *calibration* is untested — the rubric is
consistent, but the labels don't say whether P2 is the right bucket. On the 125
held-out calls only `every_filed_ticket_quotes_real_speech` is
label-independent; there I expect precision to hold better than recall, since
the disposition gates are strict, so the likelier failure is quietly dropping a
real issue — which is what the drift monitor watches for.

### Full corpus: all 140 calls

```
transcripts   140 processed, 0 failed
candidates    560 proposed by the model  (4.0 per call)
decisions     47 new · 35 corroborate · 6 quarantined · 472 rejected
evidence      0 drops — every quote on all 47 tickets matched EXACTLY
rates         new/call 0.336 · errors 0.0%
```

Three things I read off this rather than the dev-set score.

**The filter is doing the work.** 560 candidates became 82 actionable outcomes
— 85% were rejected, and the trace says why: 228 not-product (pricing, renewals,
competitor chatter, CSM report pulls), 62 raised by internal staff, 55 resolved
on the call, 54 too vague to action, 38 retracted by the customer, 22 user
error. Those are the categories the brief means by "without filing garbage", and
each one is greppable.

**Zero evidence drops across 47 tickets** is the number I trust most. Every
quote attached to every ticket was found *verbatim* in an `[EXTERNAL]` line —
no fuzzy matches, no hallucinated citations, nothing dropped. That check is
label-independent, so unlike precision and recall it means exactly as much on
the 125 held-out calls as on the dev set.

**Clustering generalises.** 8 of the 47 tickets carry more than one call. The
dev set only names one cross-call cluster; the corpus has a video-freeze bug
reported independently by four different accounts and three more three-account
clusters. Without the sequential phase-2 ordering those would have been ~13
separate tickets.

For the reviewer: 73 of the 88 queued items are marked low-risk and sweepable,
15 need a real look. That is the ratio the review design is built around.

I have not hand-graded the 125 held-out calls, so I am claiming no precision
number there — only that the failure *shape* is what I predicted: the
disposition gates are strict, so the likelier error is a quiet miss than a
fabricated ticket.

### Stability: measured, and the first measurement was wrong

Three independent cold-start passes: **22/22 on every pass**, precision/recall/F1
at 0.933/1.000/0.966 with **zero variance**. Decisions are stable even though
wording is not — which is exactly why assertions are claims about actions and
targets, never about text.

The first attempt said **11/22, recall 0.45**, and the harness was broken, not
the pipeline. Each pass shared one state directory, so pass 2 ran against pass
1's issue store — and the pipeline correctly recognised its own tickets and
resolved every candidate as a corroboration. *The idempotency layer working
perfectly is indistinguishable, to a naive grader, from extraction collapsing.*
A stability sample has to be a cold start; each pass now gets an isolated state
directory.

I'm keeping this in because it's the most useful thing I learned here: the
failure was silent, it looked exactly like a model problem, and I only caught it
because the trace showed the "missing" tickets present as corroborations against
`BB-0001`. It's now pinned by a test that asserts the counter-intuitive
behaviour directly.

Caveats: three samples show the obvious instability is absent, not that the true
pass rate is 1.0 — a real deployment wants nightly runs building a distribution.
And at higher concurrency two transcripts failed with `claude CLI exit 1`
(transport, not model). They were isolated and reported correctly, which is the
system working, but the error rate is a live metric, not a hypothetical.

## How I validated it

**93 tests**, none needing a model, over parsing, evidence, injection, the
rubric, dedup gating, the store, crash recovery, failure isolation and the
review state machine — including a test that *the provided stub really does
duplicate*, so the idempotency tests can't pass for the wrong reason. **18
worked examples** (`bark examples`) that each assert their own expectation.
**Live end-to-end runs** with the traces read by hand — how I found the
`payroll` false positive and the error-rate bug. And idempotency proven by doing
it: run, approve, publish, then run and publish again — same record counts both
times.

## AI-tool disclosure

In [`AI_USE.md`](AI_USE.md): what I designed vs. delegated, five things the tool
got wrong (including one of my own regexes), and the write-ahead log I wrote
after rejecting its outbox-string-matching approach.

## Another day, and what I left out

**With another day:** batch the phase-2 adjudications whose retrieval sets are
disjoint (the one real scaling limit); sample the holdout queue to measure how
many multi-account clusters I'm splitting; feed reviewer rejections back as
labelled negatives into the drift monitor, so this improves after launch rather
than at it; calibrate priority against what engineering actually re-ranks to.

**Deliberately left out:** embeddings (for ~30 issues, lexical retrieval is
instant, free and debuggable — revisit at a few thousand); an agent framework
(the control flow is a fixed pipeline with one order-dependent stage;
model-driven control flow would add non-determinism exactly where I worked
hardest to remove it); a real review UI (`review --html` is static; production
is Slack Block Kit with Approve/Reject buttons, same queue object);
auto-approval (`approve --auto` is a bulk action a human runs, never a scheduled
one — I wouldn't ship an unattended write path until the rejection rate had been
low for a quarter); model retry on low-confidence extractions (cheap, but trades
a clean cost model for a recall gain I can't measure on 15 labelled calls).

**For production** I'd keep the pipeline shape and swap the edges: the
`anthropic` provider with the Batch API (50% cheaper; this isn't
latency-sensitive) instead of the CLI, Postgres instead of JSON files, the
outbox pattern against real Jira/Slack clients, and the queue surfaced in Slack.
The eval and trace schema I'd keep — they're the parts that would tell me the
swap broke something.
