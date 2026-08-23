"""Model access, behind one small interface.

Three concrete providers, all interchangeable:

  anthropic   the production path: the official SDK, structured outputs,
              prompt caching on the (large, stable) system prompt.
  claude_cli  shells out to the local `claude` CLI. Used when no API key is
              configured. Same prompts, same schema, no credentials to manage.
  replay      serves recorded cassettes. Deterministic and offline, so tests
              and CI exercise the whole pipeline without touching a network
              or spending a token.

Anything above this package sees only `LLMClient.complete_json`.
"""

from .base import (
    CassetteMiss,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    ModelRefusal,
    build_client,
    resolve_provider_name,
)

__all__ = [
    "CassetteMiss",
    "LLMClient",
    "LLMError",
    "LLMRequest",
    "LLMResponse",
    "ModelRefusal",
    "build_client",
    "resolve_provider_name",
]
