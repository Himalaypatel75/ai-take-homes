"""Provider that never calls a model.

Used by `--provider replay` (cassettes only) and `--provider off` (the
deterministic stages in isolation). Reaching `invoke` at all is a bug in the
caller, so it fails loudly rather than returning something empty.
"""

from __future__ import annotations

from typing import Any

from .base import CassetteMiss, LLMRequest


class NullProvider:
    name = "null"

    def invoke(self, req: LLMRequest, model: str) -> tuple[str, dict[str, Any]]:
        raise CassetteMiss(
            f"provider is disabled but a live {req.purpose} call was attempted"
        )
