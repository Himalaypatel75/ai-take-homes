"""Configuration and tunables.

Every threshold the pipeline depends on lives here rather than being sprinkled
through the code, so that a reviewer can see the whole tuning surface at once
and the eval can report which settings produced a given number.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Bumping this invalidates the extraction cache: it is part of the cache key,
# so changing a prompt or a parsing rule forces a clean re-derivation instead
# of silently mixing outputs from two different pipeline versions.
PIPELINE_VERSION = "1.4.0"

_HERE = Path(__file__).resolve().parent
SOLUTION_DIR = _HERE.parent
EXERCISE_DIR = SOLUTION_DIR.parent


@dataclass
class Settings:
    # --- inputs -----------------------------------------------------------
    transcripts_dir: Path = EXERCISE_DIR / "transcripts"
    existing_issues_path: Path = EXERCISE_DIR / "data" / "existing_issues.json"
    dev_labels_path: Path = EXERCISE_DIR / "data" / "dev_labels.json"

    # --- outputs ----------------------------------------------------------
    state_dir: Path = SOLUTION_DIR / "state"
    logs_dir: Path = SOLUTION_DIR / "logs"
    cassette_dir: Path = SOLUTION_DIR / "cassettes"

    # --- model ------------------------------------------------------------
    provider: str = os.environ.get("BARK_PROVIDER", "auto")  # auto|anthropic|claude_cli|replay|off
    model: str = os.environ.get("BARK_MODEL", "claude-opus-5")
    effort: str = os.environ.get("BARK_EFFORT", "medium")
    max_tokens: int = 8000
    max_attempts: int = 3            # per model call, on transient failure
    request_timeout_s: int = 300
    concurrency: int = int(os.environ.get("BARK_CONCURRENCY", "6"))

    # --- evidence verification -------------------------------------------
    # A quote the model attributes to the customer must actually appear in an
    # [EXTERNAL] line. Exact match preferred; fuzzy allowed above this ratio
    # to tolerate the model normalising punctuation or dropping a filler word.
    evidence_fuzzy_threshold: float = 0.88
    # Below this, we do not trust the citation and drop the candidate.
    min_candidate_confidence: float = 0.35

    # --- de-duplication ---------------------------------------------------
    # Retrieval floor: below this we do not even ask the model to adjudicate.
    dedupe_retrieval_floor: float = 0.08
    dedupe_top_k: int = 5
    # The adjudicator must be at least this sure before we suppress a ticket.
    dedupe_min_confidence: float = 0.6

    # --- review gate ------------------------------------------------------
    auto_approvable_min_confidence: float = 0.75

    # --- observability ----------------------------------------------------
    # Relative drift in the new-ticket rate vs. the trailing baseline that
    # trips a warning. This is the "silently started mis-filing" alarm.
    drift_warn_ratio: float = 0.5
    drift_baseline_runs: int = 5

    project_key: str = "PROJ"
    slack_channel_template: str = "#cs-{owner}"

    extra: dict = field(default_factory=dict)

    def ensure_dirs(self) -> None:
        for d in (self.state_dir, self.logs_dir, self.cassette_dir):
            d.mkdir(parents=True, exist_ok=True)

    def fingerprint(self) -> dict:
        """The tuning surface, recorded into every run summary so a number can
        always be traced back to the settings that produced it."""
        d = asdict(self)
        return {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in d.items()
            if k not in {"extra"}
        }


SETTINGS = Settings()
