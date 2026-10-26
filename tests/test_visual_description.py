import asyncio
import io
import json
from unittest.mock import Mock, patch

import httpx2
import pytest
from fastapi import HTTPException
from openai import DefaultAsyncHttpx2Client
from PIL import Image

from services.api.visual_description import Describer, clean_response, describe_config, prepare


def png(mode, size, color):
    stream = io.BytesIO()
    Image.new(mode, size, color).save(stream, format="PNG")
    return stream.getvalue()


ORIGINAL = png("RGB", (100, 80), "white")
MASK = png("L", (100, 80), 255)
BOXES = [{"x": 20, "y": 10, "width": 20, "height": 30}]
ANSWER = {"summary": "Выделено небо.", "regions": [{"index": 0, "subject": "Небо",
          "certainty": "medium"}]}
COMPLETION = {"id": "test", "object": "chat.completion", "created": 0, "model": "test-model",
              "choices": [{"index": 0, "finish_reason": "stop",
                           "message": {"role": "assistant", "content": json.dumps(ANSWER)}}],
              "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50}}


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    respond = Mock(return_value=httpx2.Response(200, json=COMPLETION))
    client = DefaultAsyncHttpx2Client(transport=httpx2.MockTransport(respond),
                                     trust_env=False, follow_redirects=False)
    with patch("services.api.visual_description.DefaultAsyncHttpx2Client", return_value=client) as factory:
        yield respond, factory


def test_prepare_uses_photo_mask_and_paired_crops():
    content, indices = prepare(ORIGINAL, MASK, BOXES)
    assert indices == [0]
    assert sum(part["type"] == "image_url" for part in content) == 4
    assert all(part["image_url"]["url"].startswith("data:image/png;base64,")
               for part in content if part["type"] == "image_url")


def test_empty_mask_does_not_spend_a_call(provider):
    service = Describer()
    result = asyncio.run(service.describe(ORIGINAL, png("L", (100, 80), 0), []))
    assert result["provider"] == "none" and result["regions"] == []
    assert service.calls == 0
    provider[1].assert_not_called()


@pytest.mark.parametrize("mask,boxes", [
    (png("L", (99, 80), 255), BOXES),
    (MASK, [{"x": 90, "y": 10, "width": 20, "height": 30}]),
    (MASK, [{"x": 1.5, "y": 10, "width": 20, "height": 30}]),
    (MASK, [{}]), (MASK, {}), (b"not an image", BOXES),
])
def test_rejects_invalid_inputs(mask, boxes):
    with pytest.raises(HTTPException) as error:
        prepare(ORIGINAL, mask, boxes)
    assert error.value.status_code == 422


def test_limits_regions_to_four():
    _, indices = prepare(ORIGINAL, MASK, BOXES * 5)
    assert indices == [0, 1, 2, 3]


@pytest.mark.parametrize("answer", [
    {}, {**ANSWER, "regions": []}, {**ANSWER, "regions": ANSWER["regions"] * 2},
    {**ANSWER, "regions": [{**ANSWER["regions"][0], "index": 9}]},
    {**ANSWER, "regions": [{**ANSWER["regions"][0], "certainty": "100%"}]},
])
def test_rejects_invalid_model_response(answer):
    with pytest.raises(ValueError):
        clean_response(answer, [0])


def test_call_cache_and_budget(monkeypatch, provider):
    monkeypatch.setenv("DEEPSEEK_MAX_CALLS", "1")
    async def run():
        service = Describer()
        first = await service.describe(ORIGINAL, MASK, BOXES)
        second = await service.describe(ORIGINAL, MASK, BOXES)
        assert not first["cached"] and second["cached"]
        assert provider[0].call_count == 1
        assert first["regions"] == ANSWER["regions"]
        assert first["usage"] == COMPLETION["usage"]
        with pytest.raises(HTTPException) as error:
            await service.describe(png("RGB", (100, 80), "black"), MASK, BOXES)
        assert error.value.status_code == 429
    asyncio.run(run())


@pytest.mark.parametrize("status", [307, 401, 429, 500])
def test_provider_errors_do_not_leak_or_retry(provider, status):
    respond, _ = provider
    respond.return_value = httpx2.Response(status, text="sensitive provider detail test-only",
                                          headers={"Location": "https://other.example.invalid"})
    service = Describer()
    with pytest.raises(HTTPException) as error:
        asyncio.run(service.describe(ORIGINAL, MASK, BOXES))
    assert error.value.status_code == 502
    assert f"HTTP {status}" in error.value.detail
    assert "sensitive" not in error.value.detail and "test-only" not in error.value.detail
    assert respond.call_count == service.calls == 1


@pytest.mark.parametrize("failure,status", [(httpx2.ReadTimeout, 504), (httpx2.ConnectError, 502)])
def test_network_errors_are_safe_and_not_retried(provider, failure, status):
    respond, _ = provider
    respond.side_effect = failure("sensitive provider detail test-only")
    service = Describer()
    with pytest.raises(HTTPException) as error:
        asyncio.run(service.describe(ORIGINAL, MASK, BOXES))
    assert error.value.status_code == status
    assert "sensitive" not in error.value.detail and "test-only" not in error.value.detail
    assert respond.call_count == service.calls == 1


@pytest.mark.parametrize("body", [
    {}, {"choices": []},
    {**COMPLETION, "choices": [{**COMPLETION["choices"][0], "finish_reason": "length"}]},
    {**COMPLETION, "choices": [{**COMPLETION["choices"][0], "message": None}]},
    {**COMPLETION, "choices": [{**COMPLETION["choices"][0],
                               "message": {"role": "assistant", "content": "not JSON"}}]},
])
def test_malformed_or_incomplete_completion_is_safe(provider, body):
    provider[0].return_value = httpx2.Response(200, json=body)
    with pytest.raises(HTTPException) as error:
        asyncio.run(Describer().describe(ORIGINAL, MASK, BOXES))
    assert error.value.status_code == 502


@pytest.mark.parametrize("key,enabled", [("", False), ("test-only", True)])
def test_config_enabled_uses_openai_key(monkeypatch, key, enabled):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert asyncio.run(describe_config())["enabled"] is enabled


@pytest.mark.parametrize("base_url,expected", [
    (None, "https://api.deepseek.com/chat/completions"),
    ("https://vision.example.invalid", "https://vision.example.invalid/chat/completions"),
    ("https://vision.example.invalid/", "https://vision.example.invalid/chat/completions"),
    ("https://vision.example.invalid/v1", "https://vision.example.invalid/v1/chat/completions"),
    ("https://vision.example.invalid/v1/", "https://vision.example.invalid/v1/chat/completions"),
])
def test_openai_configuration_reaches_outgoing_request(monkeypatch, provider, base_url, expected):
    monkeypatch.setenv("OPENAI_MODEL", "test-vision-model")
    if base_url is None:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    result = asyncio.run(Describer().describe(ORIGINAL, MASK, BOXES))
    respond, factory = provider
    factory.assert_called_once_with(trust_env=False, follow_redirects=False)
    assert respond.call_count == 1
    request = respond.call_args.args[0]
    assert str(request.url) == expected
    assert request.headers["Authorization"] == "Bearer test-only"
    assert request.extensions["timeout"] == dict(connect=10, read=60, write=60, pool=60)
    body = json.loads(request.content)
    assert body["model"] == result["model"] == "test-vision-model"
    assert body["thinking"] == {"type": "disabled"}
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 1600 and body["temperature"] == .1
    assert sum(part["type"] == "image_url" for part in body["messages"][1]["content"]) == 4
