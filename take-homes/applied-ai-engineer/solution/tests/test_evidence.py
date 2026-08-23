"""Evidence verification: the gate that stops invented quotes reaching a human."""

import unittest

from bark.evidence import locate_quote, normalize, verify_candidate
from tests.support import make_candidate, make_transcript

THRESHOLD = 0.88


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.t = make_transcript(lines=[
            ("INTERNAL", "Sam", "Anything broken?"),
            ("EXTERNAL", "Dana", "The export button returns a 500 error every single time we click it."),
            ("INTERNAL", "Sam", "So the CSV download is timing out for the whole finance team."),
            ("EXTERNAL", "Dana", "Also the dashboard card says 280 but the rows underneath add up to 412."),
        ])

    def test_exact_quote_resolves_to_the_right_line(self):
        ref, why = locate_quote(
            "The export button returns a 500 error every single time we click it.", self.t, THRESHOLD)
        self.assertIsNone(why)
        self.assertEqual(ref.match, "exact")
        self.assertEqual(ref.speaker, "Dana")
        self.assertEqual(ref.utterance_idx, 1)

    def test_punctuation_and_case_differences_still_match_exactly(self):
        """Models normalise smart quotes and casing; that is transcription
        noise, not fabrication."""
        ref, why = locate_quote(
            "the export button returns a 500 error every single time we click it", self.t, THRESHOLD)
        self.assertIsNone(why)
        self.assertEqual(ref.match, "exact")

    def test_near_miss_wording_is_accepted_but_marked_fuzzy(self):
        ref, why = locate_quote(
            "The export button returns a 500 error every time we click it.", self.t, THRESHOLD)
        self.assertIsNone(why)
        self.assertEqual(ref.match, "fuzzy")
        self.assertLess(ref.match_ratio, 1.0)

    def test_invented_quote_is_rejected(self):
        ref, why = locate_quote(
            "Our entire account has been locked out since Tuesday morning.", self.t, THRESHOLD)
        self.assertIsNone(ref)
        self.assertEqual(why, "not_found")

    def test_quote_from_an_internal_speaker_is_rejected(self):
        """The brief requires issues raised by the EXTERNAL participant. A
        CSM's own words are not a customer report."""
        ref, why = locate_quote(
            "So the CSV download is timing out for the whole finance team.", self.t, THRESHOLD)
        self.assertIsNone(ref)
        self.assertEqual(why, "internal_speaker_only")

    def test_very_short_quotes_are_refused_as_non_distinctive(self):
        ref, why = locate_quote("it broke", self.t, THRESHOLD)
        self.assertIsNone(ref)
        self.assertEqual(why, "quote_too_short")

    def test_candidate_with_no_verifiable_quote_is_dropped(self):
        c = make_candidate(quotes=("Something nobody ever said on this call at all.",))
        verified, reasons = verify_candidate(c, self.t, THRESHOLD)
        self.assertIsNone(verified)
        self.assertIn("dropped:no_verifiable_evidence", reasons)

    def test_candidate_supported_only_by_internal_speech_is_dropped_with_its_own_code(self):
        c = make_candidate(quotes=("So the CSV download is timing out for the whole finance team.",))
        verified, reasons = verify_candidate(c, self.t, THRESHOLD)
        self.assertIsNone(verified)
        self.assertIn("dropped:evidence_is_internal_speech", reasons)

    def test_one_good_quote_survives_alongside_one_bad_one(self):
        c = make_candidate(quotes=(
            "Nobody said this sentence.",
            "The export button returns a 500 error every single time we click it.",
        ))
        verified, reasons = verify_candidate(c, self.t, THRESHOLD)
        self.assertIsNotNone(verified)
        self.assertEqual(len(verified.evidence), 1)
        self.assertTrue(any("quote_rejected" in r for r in reasons))

    def test_evidence_is_ordered_by_position_in_the_call(self):
        c = make_candidate(quotes=(
            "Also the dashboard card says 280 but the rows underneath add up to 412.",
            "The export button returns a 500 error every single time we click it.",
        ))
        verified, _ = verify_candidate(c, self.t, THRESHOLD)
        self.assertEqual([e.utterance_idx for e in verified.evidence], [1, 3])

    def test_normalize_folds_smart_punctuation(self):
        self.assertEqual(normalize("It’s “broken” — badly"), "it s broken badly")


if __name__ == "__main__":
    unittest.main()
