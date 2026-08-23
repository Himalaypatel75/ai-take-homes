"""Provider-agnostic model client: retries, JSON recovery, cassettes.

The rest of the codebase talks to a model only through `LLMClient.complete_json`,
which takes a prompt plus a JSON Schema and returns a parsed object. Retry
policy, response repair, and record/replay live here so no caller re-invents
them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..config import PIPELINE_VERSION, Settings


class LLMError(RuntimeError):
    """A model call failed after exhausting retries."""


class ModelRefusal(LLMError):
    """The model declined the request (safety classifier)."""


class CassetteMiss(LLMError):
    """Replay mode was asked for a call that was never recorded."""


@dataclass(frozen=True)
class LLMRequest:
    system: str          # stable across calls -> cacheable prefix
    user: str            # per-call content
    schema: dict[str, Any]
    purpose: str         # "extract" | "dedupe" — for tracing and cassette names
    max_tokens: int = 8000

    def cache_key(self, model: str) -> str:
        """Content-addressed identity of this exact call.

        Includes the pipeline version so that changing a prompt cannot quietly
        reuse an answer produced by the previous version of the prompt.
        """
        blob = json.dumps(
            {
                "v": PIPELINE_VERSION,
                "model": model,
                "purpose": self.purpose,
                "system": self.system,
                "user": self.user,
                "schema": self.schema,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class LLMResponse:
    data: dict[str, Any]
    raw_text: str
    model: str
    provider: str
    usage: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1
    from_cassette: bool = False
    latency_ms: int = 0


class Provider(Protocol):
    name: str

    def invoke(self, req: LLMRequest, model: str) -> tuple[str, dict[str, Any]]:
        """Return (raw_text, usage). Raises LLMError on failure."""


# ---------------------------------------------------------------------------
# JSON recovery
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object out of a model response.

    Structured outputs make this a no-op on the API path, but the CLI path has
    no schema enforcement, so we strip fences and, failing that, take the
    outermost balanced object. Anything else is a hard parse error that the
    retry loop turns into a repair attempt.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("empty model response")
    if m := _FENCE_RE.match(text):
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start == -1:
            raise ValueError(f"no JSON object in response: {text[:200]!r}")
        depth, end, in_str, esc = 0, -1, False, False
        for i, ch in enumerate(text[start:], start=start):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end == -1:
            raise ValueError(f"unbalanced JSON in response: {text[:200]!r}")
        parsed = json.loads(text[start:end])
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed


# ---------------------------------------------------------------------------
# Client: retries, cassettes, tracing
# ---------------------------------------------------------------------------

class LLMClient:
    """Wraps a Provider with the things every caller would otherwise re-invent:
    bounded retry with backoff, JSON repair, and cassette record/replay."""

    def __init__(
        self,
        provider: Provider,
        settings: Settings,
        *,
        record: bool = False,
        replay: bool = False,
        bypass_cassettes: bool = False,
        tracer: Any | None = None,
    ) -> None:
        self.provider = provider
        self.settings = settings
        self.record = record
        self.replay = replay
        # Stability measurement needs genuinely independent samples. With
        # cassettes on, every repeat pass would replay one recorded answer and
        # measure nothing at all.
        self.bypass_cassettes = bypass_cassettes
        self.tracer = tracer
        self.cassette_dir = Path(settings.cassette_dir)
        self.calls = 0
        self.cassette_hits = 0

    # -- cassettes ---------------------------------------------------------

    def _cassette_path(self, req: LLMRequest, model: str) -> Path:
        return self.cassette_dir / f"{req.purpose}-{req.cache_key(model)[:24]}.json"

    def _read_cassette(self, req: LLMRequest, model: str) -> LLMResponse | None:
        if self.bypass_cassettes:
            return None
        p = self._cassette_path(req, model)
        if not p.exists():
            return None
        payload = json.loads(p.read_text(encoding="utf-8"))
        return LLMResponse(
            data=payload["data"],
            raw_text=payload.get("raw_text", ""),
            model=payload.get("model", model),
            provider=f"cassette:{payload.get('provider', 'unknown')}",
            usage=payload.get("usage", {}),
            from_cassette=True,
        )

    def _write_cassette(self, req: LLMRequest, model: str, resp: LLMResponse) -> None:
        self.cassette_dir.mkdir(parents=True, exist_ok=True)
        p = self._cassette_path(req, model)
        p.write_text(
            json.dumps(
                {
                    "purpose": req.purpose,
                    "model": model,
                    "provider": resp.provider,
                    "pipeline_version": PIPELINE_VERSION,
                    "data": resp.data,
                    "raw_text": resp.raw_text,
                    "usage": resp.usage,
                    # Kept for a human reading the cassette; not part of the key.
                    "_user_preview": req.user[:400],
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    # -- main entry point --------------------------------------------------

    def complete_json(self, req: LLMRequest, model: str | None = None) -> LLMResponse:
        model = model or self.settings.model

        cached = self._read_cassette(req, model)
        if cached is not None:
            self.cassette_hits += 1
            return cached
        if self.replay:
            raise CassetteMiss(
                f"no cassette for purpose={req.purpose} key={req.cache_key(model)[:24]}. "
                "Record one with `--record` against a live provider."
            )

        last_err: Exception | None = None
        for attempt in range(1, self.settings.max_attempts + 1):
            started = time.monotonic()
            try:
                raw, usage = self.provider.invoke(req, model)
                data = extract_json(raw)
                self.calls += 1
                resp = LLMResponse(
                    data=data,
                    raw_text=raw,
                    model=model,
                    provider=self.provider.name,
                    usage=usage,
                    attempts=attempt,
                    latency_ms=int((time.monotonic() - started) * 1000),
                )
                if self.record:
                    self._write_cassette(req, model, resp)
                return resp
            except ModelRefusal:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                last_err = exc
                if self.tracer:
                    self.tracer.event(
                        "llm.retry",
                        purpose=req.purpose,
                        attempt=attempt,
                        error=type(exc).__name__,
                        message=str(exc)[:300],
                    )
                if attempt == self.settings.max_attempts:
                    break
                time.sleep(min(2 ** attempt * 0.5, 8.0))

        raise LLMError(
            f"{req.purpose} failed after {self.settings.max_attempts} attempts: {last_err}"
        ) from last_err


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def _has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def resolve_provider_name(requested: str) -> str:
    if requested != "auto":
        return requested
    if _has_api_key():
        try:
            import anthropic  # noqa: F401
            return "anthropic"
        except ImportError:
            pass
    return "claude_cli"


def build_client(
    settings: Settings,
    *,
    provider: str | None = None,
    record: bool = False,
    replay: bool = False,
    bypass_cassettes: bool = False,
    tracer: Any | None = None,
) -> LLMClient:
    name = resolve_provider_name(provider or settings.provider)

    if name == "replay":
        from .replay import NullProvider
        return LLMClient(NullProvider(), settings, replay=True, tracer=tracer)
    if name == "anthropic":
        from .anthropic_api import AnthropicProvider
        impl: Provider = AnthropicProvider(settings)
    elif name == "claude_cli":
        from .claude_cli import ClaudeCLIProvider
        impl = ClaudeCLIProvider(settings)
    elif name == "off":
        from .replay import NullProvider
        impl = NullProvider()
    else:
        raise ValueError(f"unknown provider: {name!r}")

    return LLMClient(impl, settings, record=record, replay=replay,
                     bypass_cassettes=bypass_cassettes, tracer=tracer)
