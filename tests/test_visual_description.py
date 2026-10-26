import asyncio
import io
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

from services.api.visual_description import Describer, clean_response, prepare


def png(mode, size, color):
    stream = io.BytesIO()
    Image.new(mode, size, color).save(stream, format="PNG")
    return stream.getvalue()


ORIGINAL = png("RGB", (100, 80), "white")
MASK = png("L", (100, 80), 255)
BOXES = [{"x": 20, "y": 10, "width": 20, "height": 30}]
ANSWER = {"summary": "Выделено небо.", "regions": [{"index": 0, "subject": "Небо",
          "certainty": "medium"}]}


def test_prepare_uses_photo_mask_and_paired_crops():
    content, indices = prepare(ORIGINAL, MASK, BOXES)
    assert indices == [0]
    assert sum(part["type"] == "image_url" for part in content) == 4
    assert all(part["image_url"]["url"].startswith("data:image/png;base64,")
               for part in content if part["type"] == "image_url")


def test_empty_mask_does_not_spend_a_call(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    service = Describer()
    result = asyncio.run(service.describe(ORIGINAL, png("L", (100, 80), 0), []))
    assert result["provider"] == "none" and result["regions"] == []
    assert service.calls == 0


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


def test_call_cache_and_budget(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    monkeypatch.setenv("DEEPSEEK_MAX_CALLS", "1")
    post = AsyncMock(return_value=httpx.Response(200, json={"choices": [{"finish_reason": "stop",
        "message": {"content": json.dumps(ANSWER)}}], "usage": {"total_tokens": 50}}))
    async def run():
        service = Describer()
        with patch("services.api.visual_description.httpx.AsyncClient.post", post):
            first = await service.describe(ORIGINAL, MASK, BOXES)
            second = await service.describe(ORIGINAL, MASK, BOXES)
            assert not first["cached"] and second["cached"]
            assert post.await_count == 1
            assert first["regions"] == ANSWER["regions"]
            with pytest.raises(HTTPException) as error:
                await service.describe(png("RGB", (100, 80), "black"), MASK, BOXES)
            assert error.value.status_code == 429
    asyncio.run(run())


def test_provider_errors_do_not_leak_response_or_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    async def run():
        with patch("services.api.visual_description.httpx.AsyncClient.post", AsyncMock(
                return_value=httpx.Response(401, text="sensitive provider detail"))):
            with pytest.raises(HTTPException) as error:
                await Describer().describe(ORIGINAL, MASK, BOXES)
            assert error.value.status_code == 502
            assert "sensitive" not in error.value.detail and "test-only" not in error.value.detail
    asyncio.run(run())
