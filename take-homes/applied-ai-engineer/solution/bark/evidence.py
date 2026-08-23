"""Evidence verification: the transcript is the source of truth.

The model proposes an issue and cites what the customer said. This module
checks that claim against the actual file before anything downstream is
allowed to act on it. Two properties are enforced here, deterministically:

1. **The quote is real.** If we cannot find the cited text in the transcript,
   the candidate is dropped. A ticket whose evidence was invented is worse
   than no ticket, because a human reviewer reading a plausible quote has no
   way to know it never happened.

2. **The customer said it.** The brief is explicit that issues must come from
   the *external* participant. Matching is therefore restricted to `[EXTERNAL]`
   lines; a candidate whose only support is the CSM talking is dropped as
   internal attribution.

Matching is exact-substring first. A fuzzy fallback exists because models
routinely normalise punctuation, expand contractions, or drop a filler word
when quoting — that is a transcription artifact, not a fabrication. The
threshold is deliberately high, and the match mode is recorded on every
EvidenceRef so a reviewer can see which citations were approximate.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

from .models import Candidate, EvidenceRef, Transcript

_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")

DROP_NO_EVIDENCE = "dropped:no_verifiable_evidence"
DROP_INTERNAL_ONLY = "dropped:evidence_is_internal_speech"
FLAG_FUZZY = "evidence:fuzzy_match"


def normalize(text: str) -> str:
    """Fold the differences that are transcription noise, keep the words."""
    text = unicodedata.normalize("NFKD", text or "")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("—", " ").replace("–", " ")
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _best_window_ratio(needle: str, haystack: str) -> float:
    """Similarity of the best same-length window of `haystack` to `needle`.

    Plain SequenceMatcher over a whole long utterance would be dominated by
    length mismatch, so we slide a window instead.
    """
    if not needle or not haystack:
        return 0.0
    if needle in haystack:
        return 1.0
    n, h = len(needle), len(haystack)
    if n > h:
        return difflib.SequenceMatcher(None, needle, haystack).ratio()
    best = 0.0
    step = max(1, n // 8)
    for start in range(0, h - n + 1, step):
        window = haystack[start : start + n]
        ratio = difflib.SequenceMatcher(None, needle, window).ratio()
        if ratio > best:
            best = ratio
            if best >= 0.999:
                break
    return best


def locate_quote(
    quote: str, transcript: Transcript, threshold: float
) -> tuple[EvidenceRef | None, str | None]:
    """Resolve a quote to an EXTERNAL utterance.

    Returns (evidence, failure_reason). Exactly one is non-None.
    """
    target = normalize(quote)
    if len(target) < 12:
        # Too short to be distinctive: "it's broken" would match half the corpus.
        return None, "quote_too_short"

    best_ref: EvidenceRef | None = None
    best_ratio = 0.0
    internal_hit = False

    for utt in transcript.utterances:
        body = normalize(utt.text)
        if not body:
            continue
        if target in body:
            ratio = 1.0
        else:
            ratio = _best_window_ratio(target, body)

        if utt.side == "INTERNAL":
            if ratio >= threshold:
                internal_hit = True
            continue

        if ratio > best_ratio:
            best_ratio = ratio
            best_ref = EvidenceRef(
                quote=quote.strip(),
                utterance_idx=utt.idx,
                line_no=utt.line_no,
                speaker=utt.speaker,
                match="exact" if ratio >= 0.999 else "fuzzy",
                match_ratio=round(ratio, 4),
            )

    if best_ref is not None and best_ratio >= threshold:
        return best_ref, None
    if internal_hit:
        return None, "internal_speaker_only"
    return None, "not_found"


def verify_candidate(
    candidate: Candidate, transcript: Transcript, threshold: float
) -> tuple[Candidate | None, list[str]]:
    """Attach verified evidence, or drop the candidate.

    Returns (candidate_or_None, reason_codes). Reason codes are emitted to the
    trace whether or not the candidate survives — a rising drop rate is one of
    the clearest signals that extraction quality has regressed.
    """
    reasons: list[str] = []
    refs: list[EvidenceRef] = []
    saw_internal_only = False

    for quote in candidate.raw_quotes:
        ref, why = locate_quote(quote, transcript, threshold)
        if ref is not None:
            refs.append(ref)
        else:
            reasons.append(f"quote_rejected:{why}")
            if why == "internal_speaker_only":
                saw_internal_only = True

    if not refs:
        code = DROP_INTERNAL_ONLY if saw_internal_only else DROP_NO_EVIDENCE
        reasons.append(code)
        return None, reasons

    # Cite the earliest supporting line first: reviewers read top-down.
    refs.sort(key=lambda r: r.utterance_idx)
    flags = []
    if any(r.match == "fuzzy" for r in refs):
        flags.append(FLAG_FUZZY)
        reasons.append(FLAG_FUZZY)

    from dataclasses import replace as _replace
    verified = _replace(candidate, evidence=tuple(refs))
    if flags:
        verified = verified.with_flags(*flags)
    return verified, reasons
