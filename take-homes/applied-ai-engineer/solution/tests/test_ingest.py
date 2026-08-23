"""Parsing is deterministic, exact, and covers every provided transcript."""

import unittest
from pathlib import Path
import tempfile

from bark.config import SETTINGS
from bark.ingest import TranscriptParseError, load_transcripts, parse_transcript


class TestIngest(unittest.TestCase):
    def test_parses_every_provided_transcript(self):
        """All 140 files parse. This is the check that justifies parsing the
        corpus with a regex instead of a model."""
        paths = load_transcripts(SETTINGS.transcripts_dir)
        self.assertEqual(len(paths), 140)
        for p in paths:
            t = parse_transcript(p)
            self.assertEqual(t.call_id, p.stem)
            self.assertTrue(t.utterances, f"{p.name} produced no utterances")
            self.assertTrue(t.date, f"{p.name} has no date")
            self.assertTrue(t.participants, f"{p.name} has no participants")

    def test_header_fields(self):
        t = parse_transcript(Path(SETTINGS.transcripts_dir) / "call-001.md")
        self.assertEqual(t.account, "Meridian Health")
        self.assertEqual(t.call_type, "CS Sync")
        self.assertEqual(t.date, "2026-06-15")
        self.assertEqual(t.owner, "Priya Nair")

    def test_line_numbers_point_at_the_real_line(self):
        path = Path(SETTINGS.transcripts_dir) / "call-001.md"
        t = parse_transcript(path)
        raw = path.read_text(encoding="utf-8").splitlines()
        for u in t.utterances[:20]:
            self.assertIn(u.text[:40], raw[u.line_no - 1],
                          f"line_no {u.line_no} does not contain the utterance")

    def test_internal_only_calls_are_identified(self):
        expected = {"call-007", "call-025", "call-062", "call-090", "call-106", "call-137"}
        found = {p.stem for p in load_transcripts(SETTINGS.transcripts_dir)
                 if not parse_transcript(p).has_external}
        self.assertEqual(found, expected)

    def test_content_hash_is_stable_and_content_sensitive(self):
        p = Path(SETTINGS.transcripts_dir) / "call-002.md"
        self.assertEqual(parse_transcript(p).content_sha256, parse_transcript(p).content_sha256)
        with tempfile.TemporaryDirectory() as d:
            alt = Path(d) / "call-002.md"
            alt.write_text(p.read_text(encoding="utf-8") + "\n[EXTERNAL] Dana: One more thing.\n")
            self.assertNotEqual(parse_transcript(p).content_sha256,
                                parse_transcript(alt).content_sha256)

    def test_malformed_transcript_raises_rather_than_half_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "call-666.md"
            bad.write_text("# Not a transcript\n\nJust some prose with no speakers.\n")
            with self.assertRaises(TranscriptParseError):
                parse_transcript(bad)

    def test_only_filter_selects_named_calls(self):
        paths = load_transcripts(SETTINGS.transcripts_dir, ["call-001", "call-005"])
        self.assertEqual([p.stem for p in paths], ["call-001", "call-005"])


if __name__ == "__main__":
    unittest.main()
