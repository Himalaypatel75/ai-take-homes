# AI-tool disclosure

**Tools used:** Claude Code (Claude Opus 5) throughout, as the pair I actually
build with. No Copilot, no Cursor.

Also worth stating plainly, because it is unusual: the shipped system's default
runtime provider *is* the local `claude` CLI. That is a deliberate product
choice — it makes the repo runnable from a clean checkout with no API key — not
a case of the assistant being left in the loop by accident. The production path
is `bark/llm/anthropic_api.py`.

---

## Where the seam is

**I designed, AI drafted.** Every architectural decision in this repo is mine
and I can defend each one at a whiteboard:

- the parallel-read / sequential-decide split, and *why* de-duplication cannot
  be parallelised (cluster assignment would depend on thread scheduling)
- three independent idempotency layers rather than one, because each fails
  differently
- evidence verification as a hard gate rather than a prompt instruction
- taking `signals` from the model and computing priority in code
- scoping injection quarantine to the candidate rather than the call
- what belongs on the review card, and risk-first ordering

Given those decisions, I had Claude Code draft most of the implementation, then
read every line and rewrote what did not fit. The prompt text in `extract.py`
and `dedupe.py` I wrote and iterated myself; that is where the domain judgement
lives, and delegating it would have meant not understanding my own failure
modes.

**AI drafted, I mostly kept:** the IDF retrieval index, the HTML review console,
the argparse surface, the terminal rendering, and the bulk of the test bodies
once I had specified what each test must prove.

---

## Where it got things wrong

**1. It wanted the model to output the priority.** The first draft had
`severity` and `priority` in the extraction schema. That is the obvious design
and it is wrong twice over: severity drifts between runs on identical input, and
the model anchors hard on how loudly the customer complained. The dev set has
this exact trap — a footer typo the customer calls critical. I cut both fields
and replaced them with factual `signals`, then wrote the rubric in
`priority.py`. `customer_urgency_words` is captured and shown to the reviewer
and contributes **zero** points. That is a named, tested rule
(`test_priority.py::test_customer_urgency_does_not_change_the_score`), not a
comment.

**2. It suggested quarantining the whole call on injection.** Clean, simple, and
it fails the dev set. In call-005 the caller reads out a fake system instruction
as a joke, then reports a genuine webhook bug two minutes later. Call-level
suppression loses the real report; no suppression files a wire-transfer ticket.
The defence has to be per-candidate. This is the case I most enjoyed getting
right, and it is the one where the obvious implementation is confidently broken.

**3. `\bpayroll\b` as an injection marker.** My own regex, and I only caught it
because a full run quarantined two legitimate candidates about HRIS and payroll
integration — a completely normal thing for these customers to discuss.
Tightened to the instruction-shaped forms (`payroll channel`, `notify … payroll`).
There is now a regression test naming the false positives. A security control
that buries real issues is not a security control.

**4. It proposed comparing dedup embeddings, then a model call per pair.** For a
corpus of ~30 issues that is a distributed-systems answer to an arithmetic
problem. Lexical retrieval over a few dozen documents is instant, free,
debuggable, and good enough to pick the five candidates the model should
actually look at.

**5. It kept writing `temperature=0` for determinism.** It is removed on Claude
Opus 5 and Sonnet 5 and returns a 400. More importantly it would have been a
false comfort: the honest answer to "is this stable?" is to sample the model
repeatedly and report the pass *rate*, which is what `bark eval --repeat N`
does.

---

## The clearest override

Claude Code's first `publish` implementation checked "have we already filed
this?" by looking for a matching summary string in `stubs/outbox/jira.jsonl`.

I rejected it and wrote the write-ahead log instead. The proposed version fails
in the exact window a nightly job actually hits: the process dies *between* the
sink accepting the write and us recording that it did. On restart the ledger
says nothing was written, so it writes again. Summary-matching also breaks the
moment a prompt change rewords a title — the same issue produces a new string
and therefore a twin ticket.

The replacement journals intent before the call and completion after, and
embeds the `idem_key` *in the payload* so the sink's own record carries it.
Reconciliation then reads the truth out of the outbox rather than trusting our
bookkeeping. Both crash directions are tested
(`test_idempotency.py::TestCrashRecovery`) and demonstrated
(`bark examples --name crash-recovery`).

It is more code than the suggestion. It is the difference between "usually
idempotent" and idempotent.

---

## A bug that was mine, not the tool's

Worth recording separately because it is the one that would have shipped.

My first repeated-run stability measurement reported 11/22 assertions passing
and recall of 0.45. It looked like the model falling apart under sampling. It
was my harness: each pass shared one state directory, so pass 2 ran against the
tickets pass 1 had filed, and the pipeline correctly resolved every candidate as
a corroboration of its own prior work. The idempotency layer behaving perfectly
is indistinguishable from extraction collapsing, if you are only looking at the
score.

I caught it by reading the trace and noticing the "missing" tickets were present
as corroborations against `BB-0001`. Every pass now gets an isolated state
directory, and the counter-intuitive behaviour is pinned by a test so it cannot
be mistaken for a regression again. The corrected number is 22/22 on all three
passes with zero variance.

The lesson I would take to the deep-dive: an eval that shares mutable state with
the system it is grading is measuring the wrong thing, and it fails in the
direction that looks like a model problem.

## How I verified what I delegated

- 89 tests over the deterministic core, none of which need a model.
- 22 golden assertions traceable to specific lines of `dev_labels.json`.
- Repeated-run sampling, because one green run of a non-deterministic system
  proves very little.
- I read every trace event from the first full run by hand. That is how I found
  the `payroll` false positive and a metric bug where per-candidate failures
  were inflating the transcript error rate to 100%.

## Time

Roughly five hours, over the 2–3 hour guideline. The overrun is in the eval,
the examples, and the write-up rather than in the pipeline; the core loop was
working in about two.
