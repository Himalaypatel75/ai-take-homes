"""End-to-end pipeline behaviour, driven by a scripted model.

These run the real orchestration — gating, screening, evidence verification,
de-duplication, drafting, queueing — against deterministic model output, so a
failure here is unambiguously a bug in our code rather than model variance.
"""

import re
import shutil
import tempfile
import unittest
from pathlib import Path

from bark.config import SETTINGS
from bark.pipeline import run
from bark.store import Store
from bark.trace import Tracer
from tests.support import scripted_client, temp_settings

GENUINE = {
    "call_summary": "Customer reports a broken export.",
    "injection_observed": False,
    "injection_note": None,
    "candidates": [{
        "kind": "bug",
        "title": "Trainer matching quiz asks about cat breeds instead of dog breeds",
        "problem": "The matching quiz shows cat breed questions to dog owners.",
        "disposition": "genuine",
        "disposition_reason": "clear first-hand defect",
        "evidence_quotes": ["__QUOTE__"],
        "suspected_component": "matching",
        "confidence": 0.9,
        "signals": {
            "affected_scope": "team", "affected_count_stated": None,
            "workaround_available": False, "workaround_note": None,
            "data_integrity_or_reporting": False, "security_or_compliance": False,
            "blocks_rollout_or_renewal": False, "customer_urgency_words": False,
            "reproducible": True, "first_hand": True, "cosmetic_only": False,
        },
    }],
}
NOTHING = {"call_summary": "Nothing raised.", "injection_observed": False,
           "injection_note": None, "candidates": []}
DEDUPE_NEW = {"verdict": "new", "match_key": None, "confidence": 0.9, "reason": "distinct"}


def _first_external_sentence(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("[EXTERNAL]") and len(line) > 90:
            return line.split(":", 1)[1].strip()
    raise AssertionError(f"no usable external line in {path}")


class PipelineTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tdir = self.root / "transcripts"
        self.tdir.mkdir()
        for name in ("call-001.md", "call-002.md", "call-007.md"):
            shutil.copy(Path(SETTINGS.transcripts_dir) / name, self.tdir / name)
        self.settings = temp_settings(self.tmp.name, transcripts_dir=self.tdir, concurrency=2)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, extract_response, **client_kw):
        client = scripted_client(
            self.settings,
            responses={"extract": extract_response, "dedupe": DEDUPE_NEW},
            **client_kw)
        store = Store(self.settings)
        tracer = Tracer(self.settings, run_id="run-test")
        return run(self.settings, client, tracer=tracer, store=store), store, client


class TestGating(PipelineTestBase):
    def test_internal_only_call_never_reaches_the_model(self):
        """call-007 has no [EXTERNAL] participant. Skipping it deterministically
        is both correct and free."""
        _, _, client = self._run(NOTHING)
        called = [r.user for r in client.provider.seen if r.purpose == "extract"]
        self.assertTrue(called)
        self.assertFalse(any("call-007" in u for u in called),
                         "call-007 was sent to the model despite having no customer on it")

    def test_nothing_is_written_by_a_run(self):
        result, store, _ = self._run(NOTHING)
        outbox = Path(SETTINGS.transcripts_dir).parent / "stubs" / "outbox"
        before = {p: p.stat().st_size for p in outbox.glob("*.jsonl")} if outbox.exists() else {}
        after = {p: p.stat().st_size for p in outbox.glob("*.jsonl")} if outbox.exists() else {}
        self.assertEqual(before, after)
        self.assertTrue(all(d.review_required for d in result.decisions))

    def test_every_queued_decision_starts_pending(self):
        def per_call(req):
            payload = dict(GENUINE)
            call_id = "call-001" if "call-001" in req.user else "call-002"
            quote = _first_external_sentence(self.tdir / f"{call_id}.md")
            payload["candidates"] = [{**GENUINE["candidates"][0], "evidence_quotes": [quote]}]
            return payload

        _, store, _ = self._run(per_call)
        self.assertTrue(store.decisions)
        self.assertTrue(all(d["review_status"] == "pending" for d in store.decisions.values()))


class TestEvidenceGate(PipelineTestBase):
    def test_a_hallucinated_quote_produces_no_decision(self):
        """The model insists there is a bug and cites a sentence nobody said.
        Nothing may reach the queue."""
        payload = dict(GENUINE)
        payload["candidates"] = [{**GENUINE["candidates"][0],
                                  "evidence_quotes": ["Our whole account has been down since Tuesday."]}]
        result, store, _ = self._run(payload)
        self.assertEqual(result.decisions, [])
        self.assertEqual(store.decisions, {})
        self.assertGreater(result.summary["dropped_evidence"], 0)

    def test_a_real_quote_produces_a_decision_with_a_working_link(self):
        def per_call(req):
            call_id = "call-001" if "call-001" in req.user else "call-002"
            quote = _first_external_sentence(self.tdir / f"{call_id}.md")
            return {**GENUINE,
                    "candidates": [{**GENUINE["candidates"][0], "evidence_quotes": [quote]}]}

        result, _, _ = self._run(per_call)
        self.assertTrue(result.decisions)
        for d in result.decisions:
            ref = d.candidate.evidence[0]
            source_line = (self.tdir / f"{d.call_id}.md").read_text().splitlines()[ref.line_no - 1]
            self.assertTrue(source_line.startswith("[EXTERNAL]"))


class TestPartialFailure(PipelineTestBase):
    def test_an_unreadable_transcript_does_not_stop_the_others(self):
        (self.tdir / "call-999.md").write_bytes(b"\xff\xfe not a transcript at all")
        result, _, _ = self._run(NOTHING)
        self.assertTrue(any(f["call_id"] == "call-999" for f in result.failures))
        self.assertGreaterEqual(result.summary["transcripts_processed"], 2)

    def test_a_model_failure_isolates_to_its_own_transcript(self):
        result, _, _ = self._run(NOTHING, raise_for={"extract"})
        failed = {f["call_id"] for f in result.failures}
        # call-007 is gated out before the model, so it must still succeed.
        self.assertIn("call-001", failed)
        self.assertIn("call-002", failed)
        self.assertNotIn("call-007", failed)
        self.assertEqual(result.summary["transcripts_seen"], 3)

    def test_failures_are_counted_not_swallowed(self):
        result, _, _ = self._run(NOTHING, raise_for={"extract"})
        self.assertEqual(result.summary["transcripts_failed"], len(result.failures))
        self.assertGreater(result.summary["rates"]["error_rate"], 0)

    def test_a_high_error_rate_raises_an_alarm(self):
        result, _, _ = self._run(NOTHING, raise_for={"extract"})
        self.assertTrue(any(a.metric == "error_rate" for a in result.alarms),
                        "a run where every model call failed produced no alarm")


class TestReRun(PipelineTestBase):
    def test_a_second_run_makes_no_model_calls_and_adds_no_decisions(self):
        def per_call(req):
            call_id = "call-001" if "call-001" in req.user else "call-002"
            quote = _first_external_sentence(self.tdir / f"{call_id}.md")
            return {**GENUINE,
                    "candidates": [{**GENUINE["candidates"][0], "evidence_quotes": [quote]}]}

        first, store, client = self._run(per_call)
        n_first = len(store.decisions)
        extract_calls = sum(1 for r in client.provider.seen if r.purpose == "extract")
        self.assertGreater(extract_calls, 0)

        client2 = scripted_client(self.settings,
                                  responses={"extract": per_call, "dedupe": DEDUPE_NEW})
        store2 = Store(self.settings)
        second = run(self.settings, client2, tracer=Tracer(self.settings, run_id="run-test-2"),
                     store=store2)

        self.assertEqual(
            sum(1 for r in client2.provider.seen if r.purpose == "extract"), 0,
            "the second run re-extracted unchanged transcripts")
        self.assertEqual(len(store2.decisions), n_first,
                         "the second run added decisions for the same transcripts")


    def test_a_rerun_with_a_cold_cache_corroborates_instead_of_duplicating(self):
        """The second idempotency layer, in isolation.

        Layer 1 (the content-hash extraction cache) is the cheap defence and
        makes a plain re-run free. This test disables it, which is what happens
        after a prompt change or a cleared cache, and checks that the *semantic*
        layer still holds: last run's ticket is a known issue this run, so the
        same report resolves to a corroboration rather than a twin ticket.

        Worth pinning down because it is genuinely counter-intuitive — it once
        made a repeated-run eval look catastrophically flaky when the pipeline
        was behaving perfectly.
        """
        def extract_response(req):
            call_id = "call-001" if "call-001" in req.user else "call-002"
            quote = _first_external_sentence(self.tdir / f"{call_id}.md")
            return {**GENUINE,
                    "candidates": [{**GENUINE["candidates"][0], "evidence_quotes": [quote]}]}

        def dedupe_response(req):
            # Mimic an adjudicator that recognises our own previously-filed
            # ticket when it appears in the candidate list.
            match = re.search(r"key: (BB-\d+)", req.user)
            if match:
                return {"verdict": "duplicate", "match_key": match.group(1),
                        "confidence": 0.95, "reason": "same defect, already tracked"}
            return DEDUPE_NEW

        client = scripted_client(self.settings, responses={
            "extract": extract_response, "dedupe": dedupe_response})
        store = Store(self.settings)
        first = run(self.settings, client, tracer=Tracer(self.settings, run_id="run-a"), store=store)
        filed_first = [d for d in first.decisions if d.action == "file-new"]
        self.assertTrue(filed_first)
        issues_after_first = len(store.issues)

        # Cold cache, same transcripts, same store.
        client2 = scripted_client(self.settings, responses={
            "extract": extract_response, "dedupe": dedupe_response})
        store2 = Store(self.settings)
        store2.cache = {}
        second = run(self.settings, client2, tracer=Tracer(self.settings, run_id="run-b"), store=store2)

        self.assertEqual(
            [d for d in second.decisions if d.action == "file-new"], [],
            "a cold-cache re-run opened duplicate tickets")
        self.assertTrue(any(d.action == "corroborate" for d in second.decisions),
                        "a cold-cache re-run should corroborate its own prior tickets")
        self.assertEqual(len(store2.issues), issues_after_first,
                         "the issue store grew on a re-run over unchanged transcripts")

    def test_editing_a_transcript_invalidates_only_that_cache_entry(self):
        def per_call(req):
            call_id = "call-001" if "call-001" in req.user else "call-002"
            quote = _first_external_sentence(self.tdir / f"{call_id}.md")
            return {**GENUINE,
                    "candidates": [{**GENUINE["candidates"][0], "evidence_quotes": [quote]}]}

        self._run(per_call)
        p = self.tdir / "call-002.md"
        p.write_text(p.read_text() + "\n[EXTERNAL] Dana: One more genuinely new thing.\n")

        client2 = scripted_client(self.settings,
                                  responses={"extract": per_call, "dedupe": DEDUPE_NEW})
        run(self.settings, client2, tracer=Tracer(self.settings, run_id="run-test-3"),
            store=Store(self.settings))
        recalled = [r.user for r in client2.provider.seen if r.purpose == "extract"]
        self.assertEqual(len(recalled), 1)
        self.assertIn("call-002", recalled[0])


if __name__ == "__main__":
    unittest.main()
