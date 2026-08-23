"""The priority rubric: stable, explainable, and deaf to customer tone."""

import unittest

from bark.models import Signals
from bark.priority import score_signals


class TestPriorityRubric(unittest.TestCase):
    def test_same_signals_always_give_the_same_priority(self):
        s = Signals(affected_scope="team", data_integrity_or_reporting=True)
        results = {score_signals(s).priority for _ in range(50)}
        self.assertEqual(len(results), 1)

    def test_customer_urgency_does_not_change_the_score(self):
        """The load-bearing rule. A customer calling something critical must
        not move the number; only the facts do."""
        base = Signals(affected_scope="team", workaround_available=True)
        loud = Signals(affected_scope="team", workaround_available=True,
                       customer_urgency_words=True)
        self.assertEqual(score_signals(base).score, score_signals(loud).score)
        self.assertEqual(score_signals(base).priority, score_signals(loud).priority)

    def test_urgency_is_still_recorded_for_the_reviewer(self):
        r = score_signals(Signals(customer_urgency_words=True))
        self.assertTrue(any("urgent language" in x for x in r.reasons))

    def test_data_integrity_outranks_a_loud_cosmetic_complaint(self):
        quiet_data_bug = score_signals(Signals(
            affected_scope="whole_account", data_integrity_or_reporting=True))
        loud_typo = score_signals(Signals(
            affected_scope="whole_account", cosmetic_only=True,
            customer_urgency_words=True, workaround_available=True))
        self.assertGreater(quiet_data_bug.score, loud_typo.score)

    def test_cosmetic_issues_are_floored_regardless_of_blast_radius(self):
        """A typo in every outbound email is wide, but width is not urgency."""
        r = score_signals(Signals(affected_scope="whole_account", cosmetic_only=True,
                                  workaround_available=True, customer_urgency_words=True))
        self.assertEqual(r.priority, "P4")

    def test_cosmetic_cap_does_not_hide_a_security_problem(self):
        r = score_signals(Signals(cosmetic_only=True, security_or_compliance=True,
                                  affected_scope="whole_account"))
        self.assertNotEqual(r.priority, "P4")

    def test_p0_is_never_assigned_automatically(self):
        worst = Signals(
            affected_scope="multi_account_unknown", data_integrity_or_reporting=True,
            security_or_compliance=True, blocks_rollout_or_renewal=True,
            workaround_available=False, reproducible=True, affected_count_stated=5000,
            customer_urgency_words=True)
        self.assertEqual(score_signals(worst).priority, "P1")

    def test_features_are_ranked_as_demand_not_breakage(self):
        s = Signals(affected_scope="multi_account_unknown", blocks_rollout_or_renewal=True,
                    security_or_compliance=True, workaround_available=False)
        self.assertLessEqual(score_signals(s, "Feature").score, 5)
        self.assertGreater(score_signals(s, "Bug").score, 5)

    def test_a_workaround_lowers_priority_relative_to_none(self):
        with_wa = score_signals(Signals(affected_scope="team", workaround_available=True))
        without = score_signals(Signals(affected_scope="team", workaround_available=False))
        self.assertLess(with_wa.score, without.score)

    def test_every_scoring_step_is_explained(self):
        r = score_signals(Signals(affected_scope="whole_account",
                                  data_integrity_or_reporting=True, reproducible=True))
        self.assertTrue(r.reasons)
        scored = [x for x in r.reasons if x.startswith("+") and not x.startswith("+0")]
        self.assertEqual(sum(int(x.split()[0]) for x in scored), r.score)


if __name__ == "__main__":
    unittest.main()
