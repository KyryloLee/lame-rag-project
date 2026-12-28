"""Free-tier LLM adapters: direct Groq httpx + local OpenCode CLI (zero retention)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from rag.config import Settings

DEFAULT_OPENCODE_CLI = "/Applications/OpenCode.app/Contents/Resources/opencode-cli"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(RuntimeError):
    def __init__(self, message: str, *, backend: str = "", retryable: bool = False,
                 status: int | None = None):
        super().__init__(message)
        self.backend = backend
        self.retryable = retryable
        self.status = status


@dataclass(frozen=True)
class LLMResponse:
    text: str
    backend: str
    model: str
    tokens: dict[str, int] = field(default_factory=dict)


class LLMClient(Protocol):
    backend: str
    model: str

    def generate(self, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.1) -> LLMResponse: ...


def _usage_from_openai(data: dict[str, Any]) -> dict[str, int]:
    u = data.get("usage") or {}
    return {
        "input": int(u.get("prompt_tokens", 0)),
        "output": int(u.get("completion_tokens", 0)),
        "total": int(u.get("total_tokens", 0)),
    }


class GroqClient:
    backend = "groq"

    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None,
                 model: str | None = None):
        self.settings = settings
        self.model = model or settings.groq_model
        self._transport = transport
        if not settings.groq_api_key:
            raise LLMError(
                "GROQ_API_KEY is not set. Add it to .env (see .env.example) or use "
                "`--llm opencode` / `LLM_FALLBACK=opencode`.",
                backend="groq",
            )

    def generate(self, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.1) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        effort = (self.settings.groq_reasoning_effort or "").strip().lower()
        if "gpt-oss" in self.model.lower() and effort in ("low", "medium", "high"):
            # Default "medium" reasoning can consume nearly all completion tokens on
            # Groq's free tier, truncating the JSON response mid-string.
            body["reasoning_effort"] = effort
        try:
            if self._transport is not None:
                with httpx.Client(transport=self._transport, timeout=90.0) as client:
                    resp = client.post(GROQ_URL, headers=headers, json=body)
            else:
                resp = httpx.post(GROQ_URL, headers=headers, json=body, timeout=90.0)
        except httpx.TimeoutException as exc:
            raise LLMError(f"Groq request timed out: {exc}", backend="groq", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Groq request failed: {exc}", backend="groq", retryable=True) from exc

        if resp.status_code >= 400:
            detail = ""
            try:
                payload = resp.json()
                detail = str((payload.get("error") or {}).get("message") or payload)[:400]
            except ValueError:
                detail = resp.text[:400]
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if resp.status_code == 429:
                hint = "Groq free-tier rate limit (TPM/RPD); wait or set LLM_FALLBACK=opencode"
                detail = f"{hint}: {detail}"
            elif resp.status_code in (401, 403):
                detail = f"Check GROQ_API_KEY: {detail}"
            raise LLMError(
                f"Groq HTTP {resp.status_code}: {detail}",
                backend="groq", retryable=retryable, status=resp.status_code,
            )

        data = resp.json()
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected Groq response shape: {str(data)[:300]}",
                           backend="groq") from exc
        tokens = _usage_from_openai(data)
        if choice.get("finish_reason") == "length":
            reasoning = int(
                (data.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0)
            )
            raise LLMError(
                f"Groq output truncated at max_completion_tokens={max_tokens} "
                f"(reasoning_tokens={reasoning}); lower GROQ_REASONING_EFFORT "
                "or raise the token budget.",
                backend="groq", retryable=True,
            )
        return LLMResponse(text=text.strip(), backend="groq", model=self.model,
                           tokens=tokens)


def _find_cli_path(settings: Settings) -> str:
    if settings.opencode_cli_path:
        return settings.opencode_cli_path
    if shutil.which("opencode-cli"):
        return shutil.which("opencode-cli") or DEFAULT_OPENCODE_CLI
    return DEFAULT_OPENCODE_CLI


class OpenCodeClient:
    backend = "opencode"

    def __init__(self, settings: Settings, *, model: str | None = None,
                 runner=None):
        self.settings = settings
        self.model = model or settings.opencode_model
        self.cli_path = _find_cli_path(settings)
        self._runner = runner or subprocess.run

    def generate(self, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.1) -> LLMResponse:
        payload = {
            "model": {"id": self.model, "providerID": "opencode", "variant": "low"},
            "prompt": prompt,
        }
        cmd = [self.cli_path, "api", "post", "/api/experimental/generate/text",
               "-d", json.dumps(payload)]
        try:
            proc = self._runner(cmd, capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise LLMError(
                f"OpenCode CLI unavailable at {self.cli_path}: {exc}",
                backend="opencode", retryable=True,
            ) from exc

        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if proc.returncode != 0:
            combined = stdout + "\n" + stderr
            retryable = "429" in combined or "rate_limit" in combined or "ServiceUnavailable" in combined
            msg = combined[-500:] or f"exit status {proc.returncode}"
            raise LLMError(f"OpenCode CLI error: {msg}", backend="opencode",
                           retryable=retryable, status=proc.returncode)

        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            data = obj.get("data") if isinstance(obj, dict) else None
            if isinstance(data, dict) and isinstance(data.get("text"), str):
                return LLMResponse(text=data["text"].strip(), backend="opencode",
                                   model=self.model, tokens={})
            if isinstance(obj, dict) and obj.get("_tag"):
                retryable = "rate_limit" in str(obj) or "Unavailable" in str(obj.get("_tag"))
                raise LLMError(
                    f"OpenCode error {obj.get('_tag')}: {str(obj.get('message'))[:300]}",
                    backend="opencode", retryable=retryable,
                )
        raise LLMError(f"Could not parse OpenCode CLI output: {stdout[-400:]}",
                       backend="opencode")


class FallbackClient:
    """Try primary backend, then fallback on retryable LLM errors."""

    def __init__(self, primary: LLMClient, fallback: LLMClient | None = None):
        self.primary = primary
        self.fallback = fallback
        self.backend = primary.backend
        self.model = primary.model
        self.last_backend = primary.backend
        self.last_model = primary.model
        self.last_tokens: dict[str, int] = {}

    def generate(self, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.1) -> LLMResponse:
        errors: list[str] = []
        chain = [self.primary] + ([self.fallback] if self.fallback else [])
        last_exc: LLMError | None = None
        for client in chain:
            try:
                resp = client.generate(prompt, max_tokens=max_tokens, temperature=temperature)
                self.last_backend = resp.backend
                self.last_model = resp.model
                self.last_tokens = resp.tokens
                return resp
            except LLMError as exc:
                last_exc = exc
                errors.append(f"{client.backend}: {exc}")
                if not exc.retryable:
                    break
        raise LLMError(" | ".join(errors), backend=self.primary.backend,
                       retryable=bool(last_exc and last_exc.retryable),
                       status=last_exc.status if last_exc else None)


def build_llm_client(settings: Settings, preferred: str | None = None,
                     model: str | None = None) -> LLMClient:
    backend = (preferred or settings.llm_backend or "groq").strip().lower()
    fallback_name = (settings.llm_fallback or "").strip().lower()

    def make(name: str) -> LLMClient | None:
        if name == "groq":
            if not settings.groq_api_key:
                return None
            return GroqClient(settings, model=model)
        if name == "opencode":
            return OpenCodeClient(settings, model=model)
        raise LLMError(f"Unknown LLM backend '{name}'; use groq or opencode", backend=name)

    primary = make(backend)
    if primary is None and backend == "groq":
        if fallback_name == "opencode":
            return OpenCodeClient(settings, model=model)
        raise LLMError(
            "GROQ_API_KEY is not set. Add it to .env (see .env.example), "
            "set LLM_FALLBACK=opencode, or pass `--llm opencode`.",
            backend="groq",
        )
    assert primary is not None
    fallback = make(fallback_name) if fallback_name and fallback_name != backend else None
    if fallback is None:
        return primary
    return FallbackClient(primary, fallback)


def describe_models(settings: Settings) -> dict:
    cli_path = _find_cli_path(settings)
    return {
        "default_backend": settings.llm_backend,
        "fallback": settings.llm_fallback or "none",
        "backends": [
            {
                "name": "groq",
                "model": settings.groq_model,
                "ready": bool(settings.groq_api_key),
                "note": "Free tier (10 RPM / 100 RPD / 8K TPM); needs GROQ_API_KEY",
            },
            {
                "name": "opencode",
                "model": settings.opencode_model,
                "ready": Path(cli_path).is_file(),
                "note": "Local signed-in OpenCode CLI, zero retention; free models are experimental",
            },
        ],
    }
