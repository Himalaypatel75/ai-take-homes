"""Retrieval and adjudication, including the bias toward filing when unsure."""

import tempfile
import unittest

from bark.dedupe import Deduplicator, IssueIndex, KnownIssue, load_existing_issues
from bark.config import SETTINGS
from tests.support import make_candidate, scripted_client, temp_settings

OKTA = KnownIssue(
    key="PROJ-064", type="Bug", status="Open",
    summary="SSO session expires earlier than the configured lifetime for Okta-federated users",
    description=("Okta-federated users are forced to re-authenticate well before the configured "
                 "session lifetime. Scoped to Okta IdP configurations; affected users can always "
                 "log back in successfully."),
    origin="existing")

SHIPPED_CSV = KnownIssue(
    key="PROJ-095", type="Feature", status="Shipped",
    summary="Bulk CSV export of the member roster",
    description="Admins can export the full member roster as CSV in one action. Shipped in 4.3.",
    origin="existing")


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.issues = load_existing_issues(SETTINGS.existing_issues_path)
        self.index = IssueIndex(self.issues)

    def test_ranks_the_right_issue_first_for_an_obvious_match(self):
        top = self.index.search(
            "Scheduled report timestamps are seven hours ahead of Pacific time", 3)
        self.assertEqual(top[0][0].key, "PROJ-101")

    def test_shipped_feature_dominates_for_its_own_request(self):
        top = self.index.search("Can we bulk export the member roster as a CSV?", 3)
        self.assertEqual(top[0][0].key, "PROJ-095")
        self.assertGreater(top[0][1], 0.5)

    def test_unrelated_query_retrieves_nothing_strong(self):
        top = self.index.search("The trainer matching quiz asks about cat breeds", 3)
        self.assertTrue(all(score < SETTINGS.dedupe_retrieval_floor for _, score in top),
                        f"unexpectedly strong matches: {[(i.key, s) for i, s in top]}")

    def test_ranking_is_deterministic(self):
        q = "Login redirect loop after password change"
        self.assertEqual([i.key for i, _ in self.index.search(q, 5)],
                         [i.key for i, _ in self.index.search(q, 5)])


class TestAdjudication(unittest.TestCase):
    def issues_corpus(self):
        return load_existing_issues(SETTINGS.existing_issues_path)

    def _dedup(self, response=None, **settings_kw):
        self.tmp = tempfile.TemporaryDirectory()
        s = temp_settings(self.tmp.name, **settings_kw)
        client = scripted_client(s, responses={"dedupe": response} if response else {})
        return Deduplicator(s, client), client, s

    def test_no_model_call_when_retrieval_finds_nothing(self):
        """Cost and blast radius: the model is only consulted when there is
        actually something to argue about."""
        dedup, client, _ = self._dedup()
        v = dedup.resolve(
            make_candidate(title="Trainer matching quiz asks about cat breeds",
                           quotes=("The trainer matching quiz asks about cat breeds.",)),
            [OKTA])
        self.assertEqual(v.verdict, "new")
        self.assertFalse(v.adjudicated)
        self.assertEqual(client.provider.seen, [])

    def test_confident_duplicate_is_suppressed(self):
        dedup, _, _ = self._dedup({"verdict": "duplicate", "match_key": "PROJ-064",
                                   "confidence": 0.95, "reason": "same Okta early-expiry defect"})
        v = dedup.resolve(
            make_candidate(title="Okta users logged out early",
                           quotes=("Our Okta users get logged out way before the session should end.",)),
            [OKTA])
        self.assertEqual(v.verdict, "duplicate")
        self.assertEqual(v.match_key, "PROJ-064")

    def test_underconfident_merge_files_instead_of_collapsing(self):
        """Wrongly merging buries a real bug forever; filing a duplicate costs
        someone one merge. The tie-break goes to filing.

        Uses a genuinely ambiguous candidate — same IdP vocabulary as PROJ-064,
        different failure mode — so retrieval definitely surfaces PROJ-064 and
        the adjudicator's low confidence is what decides the outcome."""
        dedup, _, _ = self._dedup({"verdict": "duplicate", "match_key": "PROJ-064",
                                   "confidence": 0.42, "reason": "possibly the same"})
        v = dedup.resolve(
            make_candidate(
                title="Okta users hit a redirect loop after a password change",
                quotes=("Our Okta federated users get stuck in a login redirect loop "
                        "after a password change and cannot re-authenticate.",)),
            self.issues_corpus())
        self.assertEqual(v.verdict, "new")
        self.assertIn("confidence", v.reason)

    def test_hallucinated_match_key_falls_back_to_filing(self):
        dedup, _, _ = self._dedup({"verdict": "duplicate", "match_key": "PROJ-999",
                                   "confidence": 0.99, "reason": "invented"})
        v = dedup.resolve(
            make_candidate(title="Okta users logged out early",
                           quotes=("Our Okta users get logged out way before the session should end.",)),
            [OKTA])
        self.assertEqual(v.verdict, "new")
        self.assertIn("unknown key", v.reason)

    def test_shipped_verdict_is_carried_through(self):
        dedup, _, _ = self._dedup({"verdict": "shipped", "match_key": "PROJ-095",
                                   "confidence": 0.97, "reason": "shipped in 4.3"})
        v = dedup.resolve(
            make_candidate(title="Want a bulk CSV export of the member roster",
                           quotes=("We would really like a bulk CSV export of the whole member roster.",)),
            [SHIPPED_CSV])
        self.assertEqual(v.verdict, "shipped")
        self.assertEqual(v.match_key, "PROJ-095")

    def test_considered_set_is_recorded_for_the_reviewer(self):
        dedup, _, _ = self._dedup({"verdict": "new", "match_key": None,
                                   "confidence": 0.9, "reason": "different failure mode"})
        v = dedup.resolve(
            make_candidate(title="Okta session expires early",
                           quotes=("Our Okta users get logged out way before the session should end.",)),
            [OKTA])
        self.assertTrue(v.considered)
        self.assertEqual(v.considered[0][0], "PROJ-064")


if __name__ == "__main__":
    unittest.main()
