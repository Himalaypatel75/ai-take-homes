"""The human gate: ordering, risk surfacing, and the approval state machine."""

import tempfile
import unittest
from pathlib import Path

from bark import review
from bark.store import Store, TrackedIssue
from tests.support import temp_settings


def decision(did, action="file-new", *, confidence=0.9, flags=(), priority="P3",
             considered=(), dedupe_conf=0.9, auto=True, call_id="call-001",
             title="Export returns 500", issue_id=None):
    return {
        "decision_id": did, "call_id": call_id, "account": "Test Corp", "owner": "Sam Oduya",
        "action": action, "priority": priority, "priority_score": 3,
        "priority_reasons": ["+3 wrong data reaching a customer report"],
        "issue_id": issue_id, "target_key": "PROJ-101" if action == "corroborate" else None,
        "auto_approvable": auto, "review_required": True, "notes": [],
        "candidate": {
            "title": title, "kind": "bug", "problem": "It fails.", "confidence": confidence,
            "flags": list(flags),
            "evidence": [{"quote": "The export button returns a 500.", "line_no": 42,
                          "speaker": "Dana", "match": "exact", "match_ratio": 1.0,
                          "utterance_idx": 7}],
        },
        "dedupe": {"verdict": "new", "match_key": None, "confidence": dedupe_conf,
                   "reason": "no tracked issue matches", "considered": list(considered)},
        "jira_payload": {"summary": title} if action == "file-new" else None,
        "slack_payload": {"channel": "#cs-sam-oduya", "text": "hi"},
    }


class ReviewTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = temp_settings(self.tmp.name)
        self.store = Store(self.settings)

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, *decisions):
        for d in decisions:
            self.store.put_decision(d["decision_id"], d)
        self.store.flush()


class TestRiskFlags(ReviewTestBase):
    def test_injection_flag_is_surfaced_in_words_a_reviewer_understands(self):
        flags = review.risk_flags(decision("d1", flags=["injection:action_marker"]))
        self.assertTrue(any("instruction-like" in f for f in flags))

    def test_fuzzy_evidence_is_surfaced(self):
        flags = review.risk_flags(decision("d1", flags=["evidence:fuzzy_match"]))
        self.assertTrue(any("approximate" in f for f in flags))

    def test_low_confidence_is_surfaced(self):
        self.assertTrue(any("low extraction confidence" in f
                            for f in review.risk_flags(decision("d1", confidence=0.4))))

    def test_a_near_miss_dedup_is_surfaced_on_a_new_ticket(self):
        """The most consequential silent error is filing a ticket that should
        have been a merge. If retrieval was close, say so."""
        flags = review.risk_flags(decision("d1", considered=[["PROJ-064", 0.41]]))
        self.assertTrue(any("lexically close" in f for f in flags))

    def test_p1_asks_for_confirmation(self):
        self.assertTrue(any("P1" in f for f in review.risk_flags(decision("d1", priority="P1"))))

    def test_a_routine_item_has_no_flags(self):
        self.assertEqual(review.risk_flags(decision("d1")), [])


class TestOrdering(ReviewTestBase):
    def test_quarantines_come_first_and_routine_items_last(self):
        self.add(
            decision("d-routine", "file-new"),
            decision("d-corr", "corroborate"),
            decision("d-quar", "quarantine", auto=False),
            decision("d-risky", "file-new", confidence=0.3, auto=False),
        )
        order = [d["decision_id"] for d in review.pending(self.store)]
        self.assertEqual(order[0], "d-quar")
        self.assertLess(order.index("d-risky"), order.index("d-routine"))
        self.assertEqual(order[-1], "d-corr")


class TestApprovalStateMachine(ReviewTestBase):
    def test_approve_marks_and_attributes(self):
        self.add(decision("d1"))
        self.assertEqual(review.approve(self.store, ["d1"], who="himalay"), ["d1"])
        rec = self.store.decisions["d1"]
        self.assertEqual(rec["review_status"], "approved")
        self.assertEqual(rec["reviewed_by"], "himalay")
        self.assertTrue(rec["reviewed_at"])

    def test_auto_sweeps_only_low_risk_items(self):
        self.add(decision("d-ok", auto=True), decision("d-risky", auto=False))
        approved = review.approve(self.store, [], who="himalay", auto=True)
        self.assertEqual(approved, ["d-ok"])
        self.assertEqual(self.store.decisions["d-risky"]["review_status"], "pending")

    def test_quarantined_items_are_never_auto_approvable(self):
        """A held item is held because a human has to look at it. Bulk approve
        must never sweep one up."""
        self.add(decision("d-quar", "quarantine", auto=False))
        self.assertEqual(review.approve(self.store, [], who="x", auto=True), [])

    def test_rejecting_records_the_reason_and_kills_the_issue(self):
        self.store.create_issue(TrackedIssue("BB-0001", "Bug", "s", "d", "P3"))
        self.add(decision("d1", issue_id="BB-0001"))
        review.reject(self.store, ["d1"], who="himalay", reason="already covered by PROJ-101")
        self.assertEqual(self.store.decisions["d1"]["review_status"], "rejected")
        self.assertEqual(self.store.decisions["d1"]["review_note"], "already covered by PROJ-101")
        self.assertEqual(self.store.issues["BB-0001"].status, "rejected")

    def test_approving_twice_is_harmless(self):
        self.add(decision("d1"))
        review.approve(self.store, ["d1"], who="a")
        self.assertEqual(review.approve(self.store, ["d1"], who="b"), [])
        self.assertEqual(self.store.decisions["d1"]["reviewed_by"], "a")

    def test_an_unknown_id_is_ignored_rather_than_crashing(self):
        self.assertEqual(review.approve(self.store, ["nope"], who="a"), [])


class TestRendering(ReviewTestBase):
    def test_text_view_shows_the_quote_and_the_transcript_link(self):
        self.add(decision("d1"))
        out = review.render_text(review.pending(self.store))
        self.assertIn("The export button returns a 500.", out)
        self.assertIn("transcripts/call-001.md#L42", out)
        self.assertIn("FILE NEW TICKET", out)

    def test_empty_queue_says_so_plainly(self):
        self.assertIn("empty", review.render_text([]))

    def test_html_console_renders_and_escapes(self):
        self.add(decision("d1", title="Export <script>alert(1)</script> breaks"))
        path = review.render_html(review.pending(self.store), Path(self.tmp.name) / "r.html")
        html = path.read_text()
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)


if __name__ == "__main__":
    unittest.main()
