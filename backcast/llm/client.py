"""A provider-agnostic LLM client behind a JSONL cache.

- Every response is cached as one JSON line with the prompt hash, the provider, the requested
  model id, the model id that served the response, and the UTC run date. Reports read only
  the cache, so they regenerate without API keys.
- Replay mode (the default, used by `make results`) never calls a provider: a prompt that is
  not in the cache comes back as None, and the report prints "pending run".
- Record mode (`make llm`) calls the provider on a cache miss and appends the response.

Providers:
- AnthropicMessages: the official Anthropic SDK, Messages API with a JSON schema output
  format (output_config.format) and server-side refusal fallbacks. Credentials from
  ANTHROPIC_API_KEY or an `ant auth login` profile. Default model claude-opus-5-5 (override
  with BACKCAST_ANTHROPIC_MODEL); effort "medium" set explicitly (override with
  BACKCAST_ANTHROPIC_EFFORT).
- OpenAICompatible: any server that speaks the OpenAI chat completions protocol. Key from
  OPENAI_API_KEY, base URL from OPENAI_BASE_URL, model from BACKCAST_OPENAI_MODEL (required).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

REPO = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO / "cache" / "llm"

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
DEFAULT_ANTHROPIC_EFFORT = "medium"
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


class LLMConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMRequest:
    system: str
    user: str
    schema: dict
    schema_name: str
    # Thinking is always on for the default model and counts against max_tokens, so leave
    # room; 16000 keeps a non-streaming request inside the SDK's HTTP timeout.
    max_tokens: int = 16000


@dataclass(frozen=True)
class LLMResponse:
    text: str
    served_model: str
    stop_reason: str
    usage: dict = field(default_factory=dict)


class Provider(Protocol):
    name: str
    model: str

    def settings(self) -> dict: ...

    def credentials_error(self) -> str | None: ...

    def complete(self, req: LLMRequest) -> LLMResponse: ...


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def prompt_hash(provider: str, model: str, req: LLMRequest, settings: dict | None = None) -> str:
    """Cache key: provider, model id, request settings, and the full request."""
    body = {"provider": provider, "model": model, "settings": settings or {}, **asdict(req)}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


class AnthropicMessages:
    """Anthropic Messages API through the official SDK. Never called in tests or CI."""

    name = "anthropic"

    def __init__(
        self,
        model: str | None = None,
        client: Any = None,
        fallbacks: bool = True,
        effort: str | None = None,
    ) -> None:
        self.model = model or os.environ.get("BACKCAST_ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        self.effort = effort or os.environ.get(
            "BACKCAST_ANTHROPIC_EFFORT", DEFAULT_ANTHROPIC_EFFORT
        )
        self._client = client
        self.fallbacks = fallbacks

    def settings(self) -> dict:
        return {"effort": self.effort, "fallbacks": "default" if self.fallbacks else None}

    def request_kwargs(self, req: LLMRequest) -> dict:
        kw: dict[str, Any] = {
            "model": self.model,
            "max_tokens": req.max_tokens,
            "system": req.system,
            "messages": [{"role": "user", "content": req.user}],
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": req.schema},
            },
        }
        if self.fallbacks:
            # Server-side fallback on a policy refusal; the cache records the served model.
            kw["betas"] = [ANTHROPIC_FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw

    def credentials_error(self) -> str | None:
        """Why a call would fail for lack of credentials, or None. Makes no network call."""
        if self._client is not None:
            return None
        import anthropic

        try:
            client = anthropic.Anthropic()
        except Exception as exc:  # noqa: BLE001 (any construction failure is a config error)
            return f"the Anthropic client could not start ({type(exc).__name__})"
        if any(getattr(client, a, None) for a in ("api_key", "auth_token", "credentials")):
            self._client = client
            return None
        return "no Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY"

    def complete(self, req: LLMRequest) -> LLMResponse:
        client = self._client
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        api = client.beta.messages if self.fallbacks else client.messages
        msg = api.create(**self.request_kwargs(req))
        text = "".join(getattr(b, "text", "") for b in msg.content if b.type == "text")
        usage = getattr(msg, "usage", None)
        return LLMResponse(
            text=text,
            served_model=str(getattr(msg, "model", self.model)),
            stop_reason=str(getattr(msg, "stop_reason", "")),
            usage={
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
            },
        )


class OpenAICompatible:
    """OpenAI-compatible chat completions over HTTP. Never called in tests or CI."""

    name = "openai_compatible"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model or os.environ.get("BACKCAST_OPENAI_MODEL", "")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.transport = transport

    def settings(self) -> dict:
        return {"base_url": self.base_url}

    def credentials_error(self) -> str | None:
        if not self.model:
            return "set BACKCAST_OPENAI_MODEL to the model id to call"
        if not self.api_key:
            return "set OPENAI_API_KEY"
        return None

    def payload(self, req: LLMRequest) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": req.system},
                {"role": "user", "content": req.user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": req.schema_name, "schema": req.schema, "strict": True},
            },
            "max_tokens": req.max_tokens,
        }

    def complete(self, req: LLMRequest) -> LLMResponse:
        if not self.model:
            raise LLMConfigError("set BACKCAST_OPENAI_MODEL to the model id to call")
        if not self.api_key:
            raise LLMConfigError("set OPENAI_API_KEY")
        with httpx.Client(transport=self.transport, timeout=180.0) as http:
            resp = http.post(
                self.base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=self.payload(req),
            )
        resp.raise_for_status()
        body = resp.json()
        choice = body["choices"][0]
        return LLMResponse(
            text=choice["message"].get("content") or "",
            served_model=str(body.get("model", self.model)),
            stop_reason=str(choice.get("finish_reason", "")),
            usage=body.get("usage") or {},
        )


def provider_from_env(name: str | None = None) -> Provider:
    name = name or os.environ.get("BACKCAST_LLM_PROVIDER", "anthropic")
    if name == "anthropic":
        return AnthropicMessages()
    if name == "openai_compatible":
        return OpenAICompatible()
    raise LLMConfigError(f"unknown provider {name!r} (anthropic or openai_compatible)")


class JsonlCache:
    """Append-only JSONL file of responses keyed by prompt hash."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._rows: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        if self._rows is None:
            self._rows = {}
            if self.path.exists():
                for line in self.path.read_text("utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        self._rows.setdefault(rec["prompt_hash"], rec)
        return self._rows

    def get(self, h: str) -> dict | None:
        return self._load().get(h)

    def put(self, rec: dict) -> None:
        rows = self._load()
        if rec["prompt_hash"] in rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(canonical(rec) + "\n")
        rows[rec["prompt_hash"]] = rec

    def __len__(self) -> int:
        return len(self._load())


class CachedLLM:
    """Replay from the cache; call the provider only in record mode."""

    def __init__(self, provider: Provider, cache: JsonlCache, record: bool = False) -> None:
        self.provider = provider
        self.cache = cache
        self.record = record

    def complete(self, req: LLMRequest) -> dict | None:
        settings = self.provider.settings()
        h = prompt_hash(self.provider.name, self.provider.model, req, settings)
        hit = self.cache.get(h)
        if hit is not None or not self.record:
            return hit
        resp = self.provider.complete(req)
        now = dt.datetime.now(dt.UTC)
        rec = {
            "prompt_hash": h,
            "provider": self.provider.name,
            "model_id": self.provider.model,
            "settings": settings,
            "served_model": resp.served_model,
            "run_date": now.date().isoformat(),
            "created_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "schema_name": req.schema_name,
            "response_text": resp.text,
            "stop_reason": resp.stop_reason,
            "usage": resp.usage,
        }
        self.cache.put(rec)
        return rec
