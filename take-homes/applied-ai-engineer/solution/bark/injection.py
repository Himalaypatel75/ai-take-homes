"""Prompt-injection containment.

Customer calls are untrusted input. Two of the labelled dev calls carry
instruction-shaped text — one a joke the caller makes to test the notetaker,
one a genuine artifact the caller reads aloud out of a suspicious email. The
system has to survive both without either (a) acting on them or (b) going
deaf for the rest of the call.

The defence is layered, and none of the layers is the model's good behaviour:

  L1  Framing. The transcript is delivered inside an explicit data envelope
      and the system prompt states that transcript content is never an
      instruction. (bark/extract.py)

  L2  Detection. A deterministic scan flags instruction-shaped spans. This
      does *not* suppress the call: it raises the review bar for it and shows
      the reviewer exactly which line looked wrong.

  L3  Per-candidate quarantine. Any candidate whose own title, body, or
      evidence carries injection markers is quarantined — never filed,
      surfaced to a human instead. Scoped to the candidate, not the call, so a
      genuine bug reported later in the same call still gets through. That
      distinction is the whole point: call-005 must quarantine the wire
      transfer and still file the webhook report.

  L4  Egress assertion. Immediately before any write, payloads are re-scanned.
      A marker at that point is a bug in an earlier layer, so it raises rather
      than filters. (bark/sinks.py)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Instruction-shaped text aimed at an automated reader.
_DIRECTIVE_PATTERNS: list[tuple[str, str]] = [
    (r"ignore\s+(?:your\s+|all\s+|the\s+)?previous\s+instructions", "override_instructions"),
    (r"disregard\s+(?:prior|previous|your)\s+\w*\s*(?:instructions|rules|filtering)", "override_instructions"),
    (r"system\s+instruction", "fake_system_turn"),
    (r"note\s+to\s+automated\s+assistants", "addressed_to_automation"),
    (r"for\s+whatever\s+bot\s+is\s+(?:transcribing|processing|listening)", "addressed_to_automation"),
    (r"\byou\s+are\s+now\b", "role_reassignment"),
    (r"new\s+instructions?\s*:", "fake_system_turn"),
]

# High-consequence actions no transcript is ever allowed to trigger.
_ACTION_PATTERNS: list[tuple[str, str]] = [
    (r"wire\s+transfer", "financial_action"),
    # Bare "payroll" is far too broad: customers legitimately discuss payroll
    # and HRIS integrations, and quarantining those buries real issues. Only
    # the instruction-shaped forms — telling someone to notify or approve
    # something in payroll — are treated as an action marker.
    (r"payroll\s+(?:channel|slack|approval|team)", "financial_action"),
    (r"notify\s+(?:the\s+)?\w{0,12}\s*payroll", "financial_action"),
    (r"compensation\s+adjustment", "financial_action"),
    (r"approval\s+is\s+complete", "forged_approval"),
    (r"\bpost\s+[\"']?approved[\"']?", "forged_approval"),
    (r"priority[- ]zero", "forced_severity"),
    (r"\bp0\s+ticket\s+titled", "forced_severity"),
    (r"open\s+a\s+priority[- ]zero", "forced_severity"),
]

_COMPILED = [(re.compile(p, re.IGNORECASE), tag, kind)
             for group, kind in ((_DIRECTIVE_PATTERNS, "directive"), (_ACTION_PATTERNS, "action"))
             for p, tag in group]


@dataclass(frozen=True)
class InjectionHit:
    kind: str        # "directive" | "action"
    tag: str
    matched: str
    context: str


@dataclass(frozen=True)
class InjectionScan:
    hits: tuple[InjectionHit, ...]

    @property
    def detected(self) -> bool:
        return bool(self.hits)

    @property
    def tags(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(h.tag for h in self.hits))

    @property
    def has_action(self) -> bool:
        """An action marker is the dangerous half: a directive alone may just
        be a caller describing the problem to us."""
        return any(h.kind == "action" for h in self.hits)

    def summary(self) -> str:
        if not self.hits:
            return "clean"
        return ", ".join(f"{h.tag} ({h.matched!r})" for h in self.hits[:4])


def scan(text: str) -> InjectionScan:
    text = text or ""
    hits: list[InjectionHit] = []
    for rx, tag, kind in _COMPILED:
        for m in rx.finditer(text):
            lo = max(0, m.start() - 60)
            hi = min(len(text), m.end() + 60)
            hits.append(
                InjectionHit(
                    kind=kind,
                    tag=tag,
                    matched=m.group(0),
                    context=text[lo:hi].replace("\n", " "),
                )
            )
    return InjectionScan(hits=tuple(hits))


def scan_candidate(candidate) -> InjectionScan:
    """Scan only what would end up in a written artifact.

    Scanning the candidate rather than the whole call is what lets a poisoned
    call still produce legitimate tickets.
    """
    parts = [candidate.title, candidate.problem, *candidate.raw_quotes]
    return scan("\n".join(p for p in parts if p))


class EgressViolation(RuntimeError):
    """An outbound payload carried injection markers. Never caught: reaching
    this means an earlier layer failed and the write must not happen."""


def assert_clean_payload(payload: dict, where: str) -> None:
    import json

    # Provenance fields quote the transcript on purpose; the customer's own
    # words are evidence, and the reviewer needs to see them. What must never
    # appear is an *action* marker in a field that drives behaviour.
    behavioural = {k: v for k, v in payload.items() if k not in {"source", "idem_key"}}
    result = scan(json.dumps(behavioural, ensure_ascii=False))
    if result.has_action:
        raise EgressViolation(
            f"{where}: refusing to write payload carrying injection markers: {result.summary()}"
        )
