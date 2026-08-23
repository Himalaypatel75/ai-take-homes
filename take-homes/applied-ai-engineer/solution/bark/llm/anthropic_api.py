"""Production provider: the official Anthropic SDK.

Two things worth pointing at:

* Structured outputs (`output_config.format`) make the schema the API's problem
  rather than ours, which removes a whole class of "the model wrapped it in
  prose" failures.
* The system prompt is large and byte-identical on every call, so it is marked
  cacheable. The per-call transcript goes in the user turn, after the
  breakpoint, which is what keeps the cache actually warm.

Note there is no `temperature`: it was removed on Claude Opus 5 / Sonnet 5 and
is rejected with a 400. Run-to-run stability is therefore established by the
repeated-run eval (see eval/harness.py), not by pinning a sampling parameter.
"""

from __future__ import annotations

from typing import Any

from ..config import Settings
from .base import LLMError, LLMRequest, ModelRefusal


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, settings: Settings) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise LLMError(
                "provider 'anthropic' needs the SDK: pip install -r requirements.txt"
            ) from exc
        self._anthropic = anthropic
        self.settings = settings
        self.client = anthropic.Anthropic(timeout=settings.request_timeout_s)

    def invoke(self, req: LLMRequest, model: str) -> tuple[str, dict[str, Any]]:
        anthropic = self._anthropic
        try:
            resp = self.client.messages.create(
                model=model,
                max_tokens=req.max_tokens,
                system=[
                    {
                        "type": "text",
                        "text": req.system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": req.user}],
                output_config={
                    "effort": self.settings.effort,
                    "format": {"type": "json_schema", "schema": req.schema},
                },
                thinking={"type": "adaptive"},
            )
        except anthropic.RateLimitError as exc:
            raise LLMError(f"rate limited: {exc}") from exc
        except anthropic.APIStatusError as exc:
            # 4xx that is not rate limiting is a bug in our request; surfacing
            # it as LLMError still lets the caller isolate this one transcript.
            raise LLMError(f"api error {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"connection error: {exc}") from exc

        if getattr(resp, "stop_reason", None) == "refusal":
            details = getattr(resp, "stop_details", None)
            raise ModelRefusal(f"model refused: {getattr(details, 'category', 'unknown')}")

        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
        usage = {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "cache_read_input_tokens": getattr(resp.usage, "cache_read_input_tokens", 0),
            "cache_creation_input_tokens": getattr(resp.usage, "cache_creation_input_tokens", 0),
        }
        return text, usage
