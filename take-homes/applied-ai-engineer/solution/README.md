# BetterBark call triage

Turns a month of customer-call transcripts into clean, de-duplicated, tracked
product issues — with a human gate in front of every write.

Python 3.11+. No dependencies required.

---

## Quick start

From a clean checkout, with no API key and nothing installed:

```bash
cd take-homes/applied-ai-engineer/solution

# 1. The guided tour — 18 worked examples, offline, no model calls, no spend.
python -m bark examples --list
python -m bark examples

# 2. The test suite — 93 tests, no model, no network.
python -m unittest discover -s tests -t .        # or: pytest -q

# 3. Score against the labelled dev set (calls 001–015). Needs a model.
python -m bark eval

# 4. Process transcripts and build a review queue. Writes nothing.
python -m bark run --only call-001,call-004,call-005

# 5. Review, approve, publish.
python -m bark review
python -m bark review --html          # → state/review.html
python -m bark approve --auto
python -m bark publish                # only now does anything reach a sink
```

Steps 1 and 2 are entirely deterministic and free. Steps 3–5 call a model.

## Model access

`--provider auto` (the default) picks the first that works:

| provider     | when                             | notes                                                                    |
|--------------|----------------------------------|--------------------------------------------------------------------------|
| `anthropic`  | `ANTHROPIC_API_KEY` is set and the SDK is installed | Production path: structured outputs, prompt caching, adaptive thinking. |
| `claude_cli` | otherwise                        | Shells out to the local `claude` CLI, reusing existing Claude Code auth. No key needed. |
| `replay`     | `--provider replay`              | Cassettes only. Deterministic, offline, free. Fails loudly on a miss.    |
| `off`        | `--provider off`                 | Deterministic stages only; any model call is an error.                   |

Default model is `claude-opus-5`; override with `--model` or `BARK_MODEL`.

## Commands

```
bark run       [--only ids] [--record] [--replay] [--provider p] [--concurrency n]
bark review    [--verbose] [--html] [--json]
bark approve   <id>... | --auto  [--who name]
bark reject    <id>... --reason "..."
bark publish   [--dry-run]
bark health    [--limit n]          run history, rates, drift alarms
bark eval      [--repeat n]         score against the dev set; n>1 measures stability
bark examples  [--list] [--name x] [--offline]
bark reset     [--yes]              clear local state, logs and outbox
```

## How it works

```
transcripts/*.md
      │
      ▼
 ① INGEST            deterministic parse → line-numbered utterances + content hash
      │
      ▼
 ② GATE              no [EXTERNAL] speaker? stop here. (6 of 140 calls, zero cost)
      │
      ▼
 ③ EXTRACT   ◀ AI    candidates + dispositions + verbatim quotes + factual signals
      │                                          ── parallel across transcripts ──
      ▼
 ④ VERIFY            every quote checked against the file, in an [EXTERNAL] line.
      │              unverifiable ⇒ dropped. This is the hallucination gate.
      ▼
 ⑤ SCREEN            non-genuine dispositions rejected; injection-bearing
      │              candidates quarantined (per candidate, not per call)
      ▼
 ⑥ DEDUPE    ◀ AI    lexical retrieval (free, deterministic) → narrow same/different
      │              judgement on the top few only
      │                                    ── sequential, ordered by call id ──
      ▼
 ⑦ PRIORITISE        fixed rubric over the extracted signals. No model.
      │
      ▼
 ⑧ DRAFT             Jira + Slack payloads from templates. No model.
      │
      ▼
 ⑨ REVIEW QUEUE      ⟵ nothing has been written anywhere
      │
      │  human: bark approve / bark reject
      ▼
 ⑩ PUBLISH           idempotent sinks + write-ahead log → stubs/outbox/
```

**AI is in two places only** — ③ and ⑥ — and in both it is asked to classify or
judge, never to decide or to rank. Everything else is code, because everything
else has a right answer that does not change between runs.

## Layout

```
bark/
  ingest.py     deterministic transcript parsing + content hashing
  extract.py    the one prompt that reads a call (schema, dispositions, signals)
  evidence.py   verifies every quote against the source file
  injection.py  four-layer prompt-injection containment
  dedupe.py     IDF retrieval + narrow adjudication
  priority.py   the severity rubric (urgency is worth zero points)
  payloads.py   Jira and Slack payload construction
  store.py      issue store, extraction cache, sink ledger, write-ahead log
  sinks.py      idempotent wrappers around the provided naive stubs
  review.py     the human gate: queue, risk flags, terminal + HTML console
  publish.py    flushing approved decisions
  pipeline.py   orchestration: parallel reads, sequential decisions
  trace.py      structured events, run metrics, drift alarms
  llm/          anthropic · claude_cli · replay providers
eval/
  golden.py     22 assertions derived from data/dev_labels.json
  harness.py    scoring, alignment, and repeated-run stability
examples/       18 documented worked examples
tests/          93 tests, no model required
```

State and output land in `solution/state/`, `solution/logs/`, and
`stubs/outbox/`. `bark reset --yes` clears them; cassettes survive.

## Results

On the labelled dev set (calls 001–015): **22/22 golden assertions**,
precision 0.93, recall 1.00, F1 0.97.

Across **three independent cold-start passes** (`bark eval --repeat 3`): 22/22
on every pass, with zero variance in precision, recall and F1. The decisions are
stable even though the wording is not — which is why the assertions are claims
about actions and targets, never about text.

Across the **full 140-call corpus**: 140 processed, 0 failed, 560 candidates →
47 new tickets, 35 corroborations, 6 quarantined, 472 rejected with a traced
reason. **Zero evidence drops** — every quote on every filed ticket matched
verbatim in an `[EXTERNAL]` line. 8 tickets cluster more than one account.

See [`WRITEUP.md`](WRITEUP.md) for what the eval catches, what would slip
through, and the stability measurement that was wrong the first time.
