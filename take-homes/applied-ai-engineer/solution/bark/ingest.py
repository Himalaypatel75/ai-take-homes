"""Deterministic transcript parsing.

No model runs here. The transcript format is machine-regular (verified across
all 140 files: every non-blank line is either a header field or
`[SIDE] Speaker: text`), so parsing it with a model would be strictly worse:
slower, costlier, and non-deterministic for a job a regex does exactly.

This stage also produces the content hash that the whole idempotency story
hangs off.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import Participant, Transcript, Utterance

_HEADER_RE = re.compile(r"^#\s*Call\s*[—\-–]\s*(?P<rest>.+?)\s*$")
_DATE_RE = re.compile(r"^Date:\s*(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})\s*·\s*Call ID:\s*(?P<call_id>[\w-]+)")
_PARTICIPANTS_RE = re.compile(r"^Participants:\s*(?P<rest>.+)$")
_UTTERANCE_RE = re.compile(r"^\[(?P<side>EXTERNAL|INTERNAL)\]\s*(?P<speaker>[^:]+):\s*(?P<text>.*)$")
_PARTICIPANT_RE = re.compile(
    r"\[(?P<side>EXTERNAL|INTERNAL)\]\s*(?P<name>[^,]+?)(?:,\s*(?P<title>[^(]+?))?\s*(?:\((?P<org>[^)]*)\))?\s*$"
)


class TranscriptParseError(ValueError):
    """Raised when a file does not look like a call transcript at all.

    Deliberately a hard error rather than a best-effort parse: a malformed
    transcript should be visibly quarantined, not silently half-read.
    """


def _split_account(header_rest: str) -> tuple[str, str]:
    """'Meridian Health × BetterBark · CS Sync' -> ('Meridian Health', 'CS Sync')"""
    call_type = ""
    account = header_rest
    if "·" in header_rest:
        account, call_type = header_rest.rsplit("·", 1)
    account = account.split("×")[0].strip()
    return account.strip(), call_type.strip()


def parse_transcript(path: str | Path) -> Transcript:
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    content_sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    lines = raw.splitlines()

    account = call_type = date = ""
    call_id = path.stem
    participants: list[Participant] = []
    utterances: list[Utterance] = []

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue

        if m := _UTTERANCE_RE.match(stripped):
            utterances.append(
                Utterance(
                    idx=len(utterances),
                    line_no=line_no,
                    side=m.group("side"),           # type: ignore[arg-type]
                    speaker=m.group("speaker").strip(),
                    text=m.group("text").strip(),
                )
            )
            continue

        if m := _HEADER_RE.match(stripped):
            account, call_type = _split_account(m.group("rest"))
            continue

        if m := _DATE_RE.match(stripped):
            date = m.group("date")
            call_id = m.group("call_id")
            continue

        if m := _PARTICIPANTS_RE.match(stripped):
            for chunk in m.group("rest").split("·"):
                chunk = chunk.strip()
                if not chunk:
                    continue
                if pm := _PARTICIPANT_RE.match(chunk):
                    participants.append(
                        Participant(
                            side=pm.group("side"),   # type: ignore[arg-type]
                            name=(pm.group("name") or "").strip(),
                            title=(pm.group("title") or "").strip(),
                            org=(pm.group("org") or "").strip(),
                        )
                    )
            continue

    if not utterances:
        raise TranscriptParseError(f"{path.name}: no speaker lines found")
    if not date:
        raise TranscriptParseError(f"{path.name}: no 'Date: … · Call ID: …' header")

    return Transcript(
        call_id=call_id,
        path=str(path),
        account=account or "unknown",
        call_type=call_type or "unknown",
        date=date,
        participants=tuple(participants),
        utterances=tuple(utterances),
        content_sha256=content_sha256,
    )


def load_transcripts(directory: str | Path, only: list[str] | None = None) -> list[Path]:
    """List transcript paths in stable call-id order.

    Order matters: cross-call de-duplication is resolved sequentially, so a
    fixed order is what makes cluster assignment reproducible between runs.
    """
    directory = Path(directory)
    paths = sorted(directory.glob("call-*.md"))
    if only:
        wanted = {o if o.endswith(".md") else f"{o}.md" for o in only}
        paths = [p for p in paths if p.name in wanted]
    return paths
