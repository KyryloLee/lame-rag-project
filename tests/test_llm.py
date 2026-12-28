"""M4: Groq httpx adapter, OpenCode CLI adapter, errors, and fallback."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest

from rag.config import Settings
from rag.llm import (
    FallbackClient,
    GroqClient,
    LLMError,
    OpenCodeClient,
    build_llm_client,
    describe_models,
)


def _groq_payload(text: str = "hello") -> dict:
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }


def test_groq_client_success_and_tokens(tmp_settings):
    s = Settings(groq_api_key="test-key")
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=_groq_payload("OK"))

    client = GroqClient(s, transport=httpx.MockTransport(handler))
    resp = client.generate("Say OK", max_tokens=12, temperature=0.1)
    assert resp.text == "OK" and resp.backend == "groq"
    assert resp.tokens == {"input": 11, "output": 3, "total": 14}
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "openai/gpt-oss-20b"
    assert seen["body"]["max_completion_tokens"] == 12
    assert seen["body"]["temperature"] == 0.1
    assert seen["body"]["reasoning_effort"] == "low"


def test_groq_reasoning_effort_only_for_oss_models():
    s = Settings(groq_api_key="test-key", groq_model="llama-3.3-70b-versatile")
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=_groq_payload("OK"))

    GroqClient(s, transport=httpx.MockTransport(handler)).generate("Say OK")
    assert "reasoning_effort" not in seen["body"]


def test_groq_truncated_output_raises_retryable_error():
    s = Settings(groq_api_key="test-key")
    truncated = {
        "choices": [{"message": {"content": '{"route":"dwh","reason":"cut'},
                     "finish_reason": "length"}],
        "usage": {
            "prompt_tokens": 900, "completion_tokens": 700, "total_tokens": 1600,
            "completion_tokens_details": {"reasoning_tokens": 662},
        },
    }
    client = GroqClient(s, transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=truncated)
    ))
    with pytest.raises(LLMError, match="truncated") as ei:
        client.generate("hi")
    assert ei.value.retryable
    assert "reasoning_tokens=662" in str(ei.value)


def test_groq_client_rate_limit_and_auth_error():
    s = Settings(groq_api_key="test-key")
    rl = GroqClient(s, transport=httpx.MockTransport(
        lambda req: httpx.Response(429, json={"error": {"message": "Rate limit reached"}})
    ))
    with pytest.raises(LLMError, match="rate limit") as ei:
        rl.generate("hi")
    assert ei.value.retryable and ei.value.status == 429

    bad = GroqClient(s, transport=httpx.MockTransport(
        lambda req: httpx.Response(401, json={"error": {"message": "invalid key"}})
    ))
    with pytest.raises(LLMError, match="GROQ_API_KEY") as ei2:
        bad.generate("hi")
    assert not ei2.value.retryable

    with pytest.raises(LLMError, match="GROQ_API_KEY is not set"):
        GroqClient(Settings())


class _Proc:
    def __init__(self, stdout: str, returncode: int = 0, stderr: str = ""):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def test_opencode_client_success_and_command_shape():
    calls: list[list[str]] = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[0].endswith("opencode-cli")
        assert cmd[1:5] == ["api", "post", "/api/experimental/generate/text", "-d"]
        body = json.loads(cmd[5])
        assert body["model"]["providerID"] == "opencode"
        assert body["model"]["id"] == "deepseek-v4.1-flash-free"
        return _Proc(json.dumps({"data": {"text": "Hello from OpenCode"}}) + "\n")

    client = OpenCodeClient(Settings(opencode_cli_path="/fake/opencode-cli"), runner=runner)
    resp = client.generate("Hi")
    assert resp.text == "Hello from OpenCode"
    assert resp.backend == "opencode" and len(calls) == 1


def test_opencode_client_rate_limit_and_missing_cli():
    def limited(cmd, **kwargs):
        return _Proc(json.dumps({
            "_tag": "ProviderRequestError", "providerID": "opencode",
            "reason": "rate_limit", "message": "Free usage limit reached",
        }) + "\nHTTP 502 Bad Gateway\n", returncode=1)

    client = OpenCodeClient(Settings(opencode_cli_path="/fake/opencode-cli"), runner=limited)
    with pytest.raises(LLMError, match="rate_limit") as ei:
        client.generate("Hi")
    assert ei.value.retryable

    def missing(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    with pytest.raises(LLMError, match="unavailable"):
        OpenCodeClient(Settings(opencode_cli_path="/fake/opencode-cli"),
                       runner=missing).generate("Hi")


def test_fallback_client_switches_on_retryable_error(tmp_settings):
    s = Settings(groq_api_key="test-key")
    groq = GroqClient(s, transport=httpx.MockTransport(
        lambda req: httpx.Response(429, json={"error": {"message": "TPM limit"}})
    ))
    opencode = OpenCodeClient(s, runner=lambda cmd, **kw: _Proc(
        json.dumps({"data": {"text": "fallback answer"}})
    ))
    client = FallbackClient(groq, opencode)
    resp = client.generate("Hi")
    assert resp.text == "fallback answer" and resp.backend == "opencode"
    assert client.last_backend == "opencode"


def test_build_llm_client_and_describe_models(tmp_settings):
    s = Settings(llm_backend="groq")
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        build_llm_client(s)
    assert isinstance(build_llm_client(s, preferred="opencode"), OpenCodeClient)
    fb = build_llm_client(Settings(llm_backend="groq", groq_api_key="k", llm_fallback="opencode"))
    assert isinstance(fb, FallbackClient)
    custom = build_llm_client(Settings(llm_backend="groq", groq_api_key="k"),
                              model="openai/gpt-oss-120b")
    assert custom.model == "openai/gpt-oss-120b"
    oc = build_llm_client(s, preferred="opencode", model="custom-free")
    assert oc.model == "custom-free"

    info = describe_models(s)
    assert info["default_backend"] == "groq"
    assert {b["name"] for b in info["backends"]} == {"groq", "opencode"}
