"""Amazon Bedrock provider: Converse request shape, auth header, answer parsing, config (no AWS account needed)."""
import asyncio
import json
import os

import httpx

os.environ.setdefault("PULSEIQ8_AI_KEYS", "test-key")

from app import config, providers  # noqa: E402
from app.config import ModelSpec, Provider  # noqa: E402


def _run(handler, **kw):
    p = Provider(name="bedrock", type="bedrock", base_url="https://bedrock-runtime.eu-west-1.amazonaws.com",
                 api_key=kw.pop("api_key", "br-key"), region="eu-west-1")
    spec = ModelSpec(tier="general", provider="bedrock", model="eu.amazon.nova-2-lite-v1:0", cloud=True)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await providers.call(c, p, spec, "You are PulseIQ8.", kw.pop("messages"), max_tokens=200,
                                        temperature=0.2, json_output=kw.pop("json_output", False), timeout=10)
    return asyncio.run(go())


def test_converse_request_and_answer():
    seen = {}

    def handler(req: httpx.Request):
        seen["path"], seen["auth"], seen["body"] = req.url.raw_path.decode(), req.headers["authorization"], json.loads(req.content)
        return httpx.Response(200, json={"output": {"message": {"role": "assistant", "content": [{"text": "Hello <think>x</think>there"}]}},
                                         "stopReason": "end_turn", "usage": {"inputTokens": 12, "outputTokens": 3}})

    res = _run(handler, messages=[{"role": "user", "content": "Hi"}, {"role": "user", "content": "again"},
                                  {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go"}])
    assert seen["path"] == "/model/eu.amazon.nova-2-lite-v1%3A0/converse"
    assert seen["auth"] == "Bearer br-key"
    b = seen["body"]
    assert b["system"] == [{"text": "You are PulseIQ8."}]
    assert b["inferenceConfig"] == {"maxTokens": 200, "temperature": 0.2}
    assert [m["role"] for m in b["messages"]] == ["user", "assistant", "user"]   # consecutive user turns merged
    assert b["messages"][0]["content"] == [{"text": "Hi"}, {"text": "again"}]
    assert res.text == "Hello there" and res.usage == {"input_tokens": 12, "output_tokens": 3}


def test_images_and_json_hint():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"output": {"message": {"content": [{"text": "{}"}]}}, "usage": {}})

    _run(handler, json_output=True, messages=[{"role": "user", "content": "what is this",
                                                "images": [{"media_type": "image/png", "data": "QUJD"}]}])
    content = seen["body"]["messages"][0]["content"]
    assert content[0] == {"image": {"format": "png", "source": {"bytes": "QUJD"}}}
    assert "JSON" in seen["body"]["system"][0]["text"]


def test_auth_error_is_not_retried():
    res = None
    try:
        _run(lambda req: httpx.Response(403, json={"message": "no access"}), messages=[{"role": "user", "content": "x"}])
    except providers.ProviderError as e:
        res = e
    assert res is not None and res.retryable is False and res.status == 403


def test_config_region_endpoint_and_models():
    for k, v in {"AWS_REGION": "eu-central-1", "AWS_BEARER_TOKEN_BEDROCK": "k", "BEDROCK_GENERAL_MODEL": "eu.amazon.nova-pro-v1:0"}.items():
        os.environ[k] = v
    try:
        s = config.load()
    finally:
        for k in ("AWS_REGION", "AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_GENERAL_MODEL"):
            os.environ.pop(k, None)
    b = s.providers["bedrock"]
    assert b.base_url == "https://bedrock-runtime.eu-central-1.amazonaws.com" and b.configured
    assert any(m.provider == "bedrock" and m.model == "eu.amazon.nova-pro-v1:0" and m.cloud for m in s.tiers["general"].models)
    assert any(m.key == "bedrock:eu.amazon.nova-2-lite-v1:0" for m in s.tiers["fast"].models)   # default model


def test_bedrock_only():
    os.environ.update({"PULSEIQ8_PROVIDERS": "bedrock", "AWS_BEARER_TOKEN_BEDROCK": "k"})
    try:
        s = config.load()
    finally:
        for k in ("PULSEIQ8_PROVIDERS", "AWS_BEARER_TOKEN_BEDROCK"):
            os.environ.pop(k, None)
    for tier in s.tiers.values():   # no Ollama model (deepseek-coder-v2, qwen3 …) anywhere
        assert tier.models and all(m.provider == "bedrock" for m in tier.models)
