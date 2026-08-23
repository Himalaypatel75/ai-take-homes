"""Fallback provider: the local `claude` CLI in non-interactive mode.

Why this exists: the exercise has to run on a clean checkout without anyone
provisioning an API key. `claude -p` reuses the developer's existing Claude
Code auth, so the pipeline is genuinely runnable end to end out of the box.

It is a prototype path, not the production one. The CLI has no structured
output, so the schema is stated in the prompt and validated on our side, and
every tool is disabled so the call is a pure text-in / text-out completion.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

from ..config import Settings
from .base import LLMError, LLMRequest

_DISABLED_TOOLS = "Bash,Read,Write,Edit,NotebookEdit,WebFetch,WebSearch,Glob,Grep,Task,TodoWrite"


class ClaudeCLIProvider:
    name = "claude_cli"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.binary = shutil.which("claude")
        if not self.binary:
            raise LLMError("provider 'claude_cli' requires the `claude` CLI on PATH")

    def invoke(self, req: LLMRequest, model: str) -> tuple[str, dict[str, Any]]:
        # The CLI cannot enforce a JSON schema, so it is restated in-band and
        # validated by the caller. Kept out of `req.system` so the API path's
        # cacheable prefix stays identical between providers.
        system = (
            f"{req.system}\n\n"
            "## Output contract\n"
            "Reply with a single raw JSON object and nothing else: no prose, no "
            "explanation, no markdown code fence. It must validate against this "
            "JSON Schema:\n"
            f"{json.dumps(req.schema, separators=(',', ':'))}"
        )
        cmd = [
            self.binary, "-p", req.user,
            "--model", model,
            "--output-format", "json",
            "--system-prompt", system,
            "--disallowed-tools", _DISABLED_TOOLS,
            "--strict-mcp-config",
            "--max-turns", "1",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.settings.request_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise LLMError(f"claude CLI timed out after {self.settings.request_timeout_s}s") from exc

        if proc.returncode != 0:
            raise LLMError(f"claude CLI exit {proc.returncode}: {proc.stderr[:400]}")

        try:
            envelope = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise LLMError(f"claude CLI returned non-JSON envelope: {proc.stdout[:300]!r}") from exc

        if envelope.get("is_error") or envelope.get("subtype") != "success":
            raise LLMError(f"claude CLI reported failure: {envelope.get('result', '')[:300]}")

        usage = envelope.get("usage", {}) or {}
        return envelope.get("result", ""), {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
            "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
            "cost_usd": envelope.get("total_cost_usd", 0.0),
        }
