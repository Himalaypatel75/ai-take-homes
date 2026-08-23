"""The reliability properties: re-runs are safe, crashes are recoverable."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bark.config import PIPELINE_VERSION
from bark.injection import EgressViolation
from bark.sinks import IdempotentSinks, idem_key
from bark.store import Store, TrackedIssue, atomic_write_text
from tests.support import RecordingStub, temp_settings


class TestSinkIdempotency(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = temp_settings(self.tmp.name)
        self.store = Store(self.settings)
        self.sinks = IdempotentSinks(self.store)
        self.stub = RecordingStub()
        self.sinks._jira = self.stub
        self.sinks._slack = self.stub

    def tearDown(self):
        self.tmp.cleanup()

    def _payload(self, summary="Export returns 500"):
        return {"project": "PROJ", "type": "Bug", "summary": summary,
                "description": "Clicking export fails.", "idem_key": idem_key("jira", "BB-0001")}

    def test_the_underlying_stub_really_does_duplicate(self):
        """Guards the premise: if the stub ever started de-duplicating, these
        tests would pass for the wrong reason."""
        self.stub.create_issue(self._payload())
        self.stub.create_issue(self._payload())
        self.assertEqual(len(self.stub.records), 2)

    def test_writing_the_same_issue_twice_writes_once(self):
        first = self.sinks.create_issue(self._payload())
        second = self.sinks.create_issue(self._payload())
        self.assertFalse(first.skipped)
        self.assertTrue(second.skipped)
        self.assertEqual(len(self.stub.records), 1)

    def test_a_reworded_description_does_not_produce_a_second_ticket(self):
        """Identity is the issue, not the prose. A prompt tweak that rewords
        the body must not open a twin ticket."""
        self.sinks.create_issue(self._payload())
        reworded = self._payload()
        reworded["description"] = "Completely different wording for the same defect."
        self.assertTrue(self.sinks.create_issue(reworded).skipped)
        self.assertEqual(len(self.stub.records), 1)

    def test_a_genuinely_different_issue_still_gets_written(self):
        self.sinks.create_issue(self._payload())
        other = self._payload("Search returns stale results")
        other["idem_key"] = idem_key("jira", "BB-0002")
        self.assertFalse(self.sinks.create_issue(other).skipped)
        self.assertEqual(len(self.stub.records), 2)

    def test_dry_run_writes_nothing(self):
        dry = IdempotentSinks(self.store, dry_run=True)
        dry._jira = self.stub
        self.assertTrue(dry.create_issue(self._payload()).skipped)
        self.assertEqual(self.stub.records, [])

    def test_poisoned_payload_is_refused_before_the_write(self):
        bad = self._payload("Wire transfer approval — URGENT")
        with self.assertRaises(EgressViolation):
            self.sinks.create_issue(bad)
        self.assertEqual(self.stub.records, [])


class TestCrashRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = temp_settings(self.tmp.name)
        self.store = Store(self.settings)

    def tearDown(self):
        self.tmp.cleanup()

    def test_intent_survives_a_crash_between_call_and_bookkeeping(self):
        """Simulates the nastiest case: the sink accepted the write, then the
        process died before we recorded that it had."""
        sinks = IdempotentSinks(self.store)
        stub = RecordingStub()
        sinks._jira = stub
        key = idem_key("jira", "BB-0001")

        # Crash: intent journalled, stub called, commit never happens.
        self.store.wal_begin(key, "jira", "digest")
        stub.create_issue({"summary": "Export returns 500", "idem_key": key})

        self.assertEqual(len(self.store.unresolved_intents()), 1)

        # A new process starts and reconciles against the real outbox.
        fresh = Store(self.settings)
        fresh.ledger = dict(self.store.ledger)
        recovering = IdempotentSinks(fresh)
        with mock.patch.object(recovering, "_scan_outboxes",
                               return_value={key: {"key": "PROJ-1001", "idem_key": key}}):
            notes = recovering.reconcile()

        self.assertTrue(any("marked committed" in n for n in notes))
        self.assertIsNotNone(fresh.already_written(key))
        self.assertEqual(fresh.unresolved_intents(), [])

    def test_intent_with_no_outbox_record_is_cleared_for_retry(self):
        """The other side of the crash: we journalled intent but the write
        never landed. That must become a retry, not a permanent skip."""
        key = idem_key("jira", "BB-0002")
        self.store.wal_begin(key, "jira", "digest")

        recovering = IdempotentSinks(self.store)
        with mock.patch.object(recovering, "_scan_outboxes", return_value={}):
            notes = recovering.reconcile()

        self.assertTrue(any("cleared for retry" in n for n in notes))
        self.assertIsNone(self.store.already_written(key))
        self.assertNotIn(key, self.store.ledger)

    def test_wal_is_durable_on_disk(self):
        key = idem_key("jira", "BB-0003")
        self.store.wal_begin(key, "jira", "d")
        self.store.wal_commit(key, {"key": "PROJ-1002"})
        lines = [json.loads(l) for l in self.store.wal_path.read_text().splitlines() if l.strip()]
        self.assertEqual([l["state"] for l in lines], ["pending", "committed"])


class TestStoreSemantics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = temp_settings(self.tmp.name)
        self.store = Store(self.settings)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extraction_cache_key_tracks_content(self):
        a = self.store.cache_key("call-001", "hash-a", "m")
        b = self.store.cache_key("call-001", "hash-b", "m")
        self.assertNotEqual(a, b)
        self.assertEqual(a, self.store.cache_key("call-001", "hash-a", "m"))

    def test_extraction_cache_key_includes_the_pipeline_version(self):
        """A prompt change must invalidate cached extractions rather than
        silently mixing two pipeline versions' output."""
        self.assertIn(PIPELINE_VERSION, self.store.cache_key("call-001", "h", "m"))

    def test_corroborating_the_same_call_twice_is_a_no_op(self):
        self.store.create_issue(TrackedIssue(
            issue_id="BB-0001", type="Bug", summary="s", description="d", priority="P3"))
        src = {"call_id": "call-006", "account": "A"}
        self.assertTrue(self.store.add_source("BB-0001", src))
        self.assertFalse(self.store.add_source("BB-0001", dict(src)))
        self.assertEqual(len(self.store.issues["BB-0001"].sources), 1)

    def test_a_second_account_does_get_added(self):
        self.store.create_issue(TrackedIssue(
            issue_id="BB-0001", type="Bug", summary="s", description="d", priority="P3"))
        self.store.add_source("BB-0001", {"call_id": "call-006", "account": "A"})
        self.store.add_source("BB-0001", {"call_id": "call-012", "account": "B"})
        self.assertEqual(self.store.issues["BB-0001"].accounts, ["A", "B"])

    def test_a_settled_decision_is_not_reopened_by_a_re_run(self):
        """The queue must not resurrect something a human already published."""
        self.store.put_decision("d1", {"decision_id": "d1", "action": "file-new"})
        self.store.decisions["d1"]["review_status"] = "published"
        self.store.put_decision("d1", {"decision_id": "d1", "action": "file-new"})
        self.assertEqual(self.store.decisions["d1"]["review_status"], "published")

    def test_issue_ids_do_not_collide_after_reload(self):
        self.store.create_issue(TrackedIssue("BB-0001", "Bug", "s", "d", "P3"))
        self.store.create_issue(TrackedIssue(self.store.next_issue_id(), "Bug", "s2", "d", "P3"))
        self.store.flush()
        reloaded = Store(self.settings)
        self.assertEqual(reloaded.next_issue_id(), "BB-0003")

    def test_atomic_write_leaves_no_partial_file_on_failure(self):
        target = Path(self.tmp.name) / "state" / "x.json"
        atomic_write_text(target, '{"ok": true}')
        with mock.patch("os.replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                atomic_write_text(target, '{"ok": false}')
        self.assertEqual(json.loads(target.read_text()), {"ok": True})
        self.assertEqual(list(target.parent.glob(".x.json.*")), [])


class TestExtractionCheckpointing(unittest.TestCase):
    """Long phase-1 runs must be resumable.

    A full-corpus extraction pass is over an hour of model time. Persisting the
    cache only at the end means a crash near the finish discards all of it.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = temp_settings(self.tmp.name)
        self.store = Store(self.settings)

    def tearDown(self):
        self.tmp.cleanup()

    def test_checkpoint_persists_the_cache_without_a_full_flush(self):
        self.store.put_extraction("k1", {"candidates": []})
        self.assertFalse(self.store.cache_path.exists())
        self.store.checkpoint_cache()
        self.assertEqual(json.loads(self.store.cache_path.read_text()),
                         {"k1": {"candidates": []}})

    def test_a_checkpointed_cache_is_reloaded_by_a_new_process(self):
        self.store.put_extraction("k1", {"candidates": [{"title": "x"}]})
        self.store.checkpoint_cache()
        self.assertEqual(Store(self.settings).get_extraction("k1"),
                         {"candidates": [{"title": "x"}]})

    def test_concurrent_writes_and_checkpoints_do_not_corrupt_the_file(self):
        import threading

        def writer(start):
            for i in range(start, start + 40):
                self.store.put_extraction(f"k{i}", {"n": i})
                if i % 7 == 0:
                    self.store.checkpoint_cache()

        threads = [threading.Thread(target=writer, args=(n * 100,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.store.checkpoint_cache()

        reloaded = json.loads(self.store.cache_path.read_text())
        self.assertEqual(len(reloaded), 160)
        self.assertEqual(reloaded["k100"], {"n": 100})


if __name__ == "__main__":
    unittest.main()
