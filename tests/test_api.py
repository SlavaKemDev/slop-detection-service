import asyncio
import base64
import io
import json
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from PIL import Image

from services.api import app as gateway
from services.inference import app as worker
from services.common.http import MAX_BODY, MAX_UPLOAD


def image_bytes(fmt="PNG", size=(40, 24)):
    stream = io.BytesIO()
    Image.new("RGB", size, "#abcdee").save(stream, fmt)
    return stream.getvalue()


class Detector:
    device = "cpu"
    model_name = "test-only"
    precision = "float32"
    checkpoint_sha256 = "test-only"

    def predict(self, image, mode="normal", progress=None, cancelled=None):
        if mode == "advanced":
            for completed in range(3):
                progress(completed, 2)
        mask = np.zeros((image.height, image.width), np.uint8)
        mask[4:8, 10:16] = 255
        return SimpleNamespace(mask=mask, inference_ms=12.5)


@pytest.fixture
def worker_client():
    worker.app.state.detector = Detector()
    worker.app.state.lock = threading.Lock()
    # Do not enter lifespan: these API tests never load a production model.
    client = TestClient(worker.app)
    try:
        yield client
    finally:
        client.close()


def test_worker_returns_binary_native_mask_and_overlay(worker_client):
    response = worker_client.post("/analyze", files={"file": ("photo.png", image_bytes())})
    assert response.status_code == 200
    body = response.json()
    assert body["manipulated"] is True
    assert body["area_fraction"] == 24 / (40 * 24)
    assert (body["width"], body["height"]) == (40, 24)
    assert body["device"] == "cpu"
    assert response.headers["cache-control"] == "no-store"
    mask = Image.open(io.BytesIO(base64.b64decode(body["mask_base64"])))
    overlay = Image.open(io.BytesIO(base64.b64decode(body["overlay_base64"])))
    assert mask.mode == "L" and mask.size == overlay.size == (40, 24)
    assert set(np.unique(mask)) == {0, 255}
    np.testing.assert_array_equal(np.asarray(overlay)[0, 0], [171, 205, 238])


@pytest.mark.parametrize("payload,status", [(b"not an image", 422), (b"", 422),
                                                (image_bytes("GIF"), 415),
                                                (b"x" * (MAX_UPLOAD + 1), 413)])
def test_reject_invalid_upload(worker_client, payload, status):
    assert worker_client.post("/analyze", files={"file": ("image", payload)}).status_code == status


def test_reject_large_dimensions(monkeypatch):
    monkeypatch.setattr(worker, "MAX_PIXELS", 12)
    with pytest.raises(HTTPException) as error:
        worker.decode_image(image_bytes(size=(5, 3)))
    assert error.value.status_code == 413


def test_reject_animated_webp(worker_client):
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(stream, "WEBP", save_all=True,
        append_images=[Image.new("RGB", (8, 8), "blue")], duration=100, loop=0)
    assert worker_client.post("/analyze", files={"file": ("x.webp", stream.getvalue())}).status_code == 415


def test_exif_preview_matches_raw_mask_dimensions(worker_client):
    image = Image.new("RGB", (40, 24), "red")
    exif = Image.Exif()
    exif[274] = 6
    stream = io.BytesIO()
    image.save(stream, "JPEG", exif=exif)
    result = worker_client.post("/analyze", files={"file": ("x.jpg", stream.getvalue())}).json()
    preview = Image.open(io.BytesIO(base64.b64decode(result["original_base64"])))
    assert preview.size == (40, 24) and not preview.getexif().get(274)
    assert (result["width"], result["height"]) == preview.size


@pytest.mark.parametrize("mode", ["normal", "advanced"])
def test_busy_model_and_health(worker_client, mode):
    assert worker.app.state.lock.acquire(False)
    try:
        assert worker_client.get("/health").status_code == 200
        response = worker_client.post(f"/analyze?mode={mode}", files={"file": ("image", image_bytes())})
        assert response.status_code == 429
        assert response.headers["retry-after"] == "2"
    finally:
        worker.app.state.lock.release()


def test_advanced_progress_and_final_result(worker_client):
    response = worker_client.post("/analyze?mode=advanced", files={"file": ("image", image_bytes())})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.headers["cache-control"] == "no-store"
    messages = [json.loads(line) for line in response.iter_lines()]
    assert messages[:-1] == [dict(type="progress", completed=i, total=2, percent=i * 50) for i in range(3)]
    assert messages[-1]["type"] == "result"
    result = messages[-1]["result"]
    assert result["mode"] == "advanced" and result["manipulated"] is True
    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_base64"])))
    assert mask.mode == "L" and mask.size == (40, 24)
    assert set(np.unique(mask)) == {0, 255}
    assert not worker.app.state.lock.locked()


def test_advanced_validation_happens_before_stream(worker_client):
    response = worker_client.post("/analyze?mode=advanced", files={"file": ("image", b"bad")})
    assert response.status_code == 422 and "detail" in response.json()
    assert not worker.app.state.lock.locked()


@pytest.mark.parametrize("app,path", [(worker.app, "/analyze"), (gateway.app, "/api/analyze")])
def test_reject_unknown_mode(app, path):
    client = TestClient(app)
    try:
        response = client.post(path + "?mode=unknown", files={"file": ("image", image_bytes())})
    finally:
        client.close()
    assert response.status_code == 422


def test_advanced_failure_is_safe_terminal_message(monkeypatch, worker_client):
    def fail(*args, **kwargs):
        raise RuntimeError("private backend details")

    monkeypatch.setattr(worker.app.state.detector, "predict", fail)
    response = worker_client.post("/analyze?mode=advanced", files={"file": ("image", image_bytes())})
    messages = [json.loads(line) for line in response.iter_lines()]
    assert response.status_code == 200 and len(messages) == 1
    assert messages[0]["type"] == "error" and "private" not in messages[0]["detail"]
    assert not worker.app.state.lock.locked()


def test_disconnect_keeps_lock_until_current_tile_ends():
    finish_tile, cancelled_seen = threading.Event(), threading.Event()

    class BlockingDetector(Detector):
        def predict(self, image, mode="normal", progress=None, cancelled=None):
            progress(0, 1)
            assert finish_tile.wait(5)
            if cancelled():
                cancelled_seen.set()
                raise InterruptedError
            return super().predict(image)

    async def scenario():
        lock = threading.Lock()
        worker.app.state.detector, worker.app.state.lock = BlockingDetector(), lock
        upload = UploadFile(filename="image.png", file=io.BytesIO(image_bytes()))
        response = await worker.analyze(upload, mode="advanced")
        try:
            assert json.loads(await anext(response.body_iterator))["type"] == "progress"
            await response.body_iterator.aclose()
            assert lock.locked()  # Closing the HTTP stream cannot interrupt the tile itself.
            finish_tile.set()
            assert await asyncio.to_thread(lock.acquire, True, 5)
            lock.release()
            assert cancelled_seen.is_set()
        finally:
            finish_tile.set()
            await response.body_iterator.aclose()

    asyncio.run(scenario())


def test_unlock_after_invalid_upload(worker_client):
    worker_client.post("/analyze", files={"file": ("image", b"bad")})
    assert worker_client.post("/analyze", files={"file": ("image", image_bytes())}).status_code == 200


def test_body_limit_before_multipart(worker_client):
    response = worker_client.post("/analyze", content=b"short", headers={"Content-Length": str(MAX_BODY + 1)})
    assert response.status_code == 413


def test_chunked_body_limit(monkeypatch, worker_client):
    from services.common import http
    monkeypatch.setattr(http, "MAX_BODY", 128)
    response = worker_client.post("/analyze", content=iter([b"x" * 100, b"x" * 100]),
                                  headers={"content-type": "multipart/form-data; boundary=x"})
    assert response.status_code == 413


@pytest.mark.parametrize("mode,status", [("ok", 200), ("busy", 429), ("offline", 503),
                                       ("timeout", 504), ("invalid", 502)])
def test_gateway_errors(monkeypatch, mode, status):
    def respond(request):
        if mode == "offline":
            raise httpx.ConnectError("offline", request=request)
        if mode == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if mode == "invalid":
            return httpx.Response(200, text="bad")
        return httpx.Response(429 if mode == "busy" else 200, json={"status": mode})

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    with TestClient(gateway.app) as client:
        assert client.get("/api/health").status_code == status
        assert client.post("/api/analyze", files={"file": ("image", image_bytes())}).status_code == status


class ProgressStream(httpx.AsyncByteStream):
    def __init__(self, fail=False):
        self.fail, self.closed = fail, False

    async def __aiter__(self):
        yield b'{"type":"progress","completed":0,"total":1,"percent":0}\n'
        if self.fail:
            raise httpx.ReadError("private upstream details")
        yield b'{"type":"result","result":{"mode":"advanced"}}\n'

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("fail", [False, True])
def test_gateway_streams_progress_and_closes_upstream(monkeypatch, fail):
    stream = ProgressStream(fail)

    def respond(request):
        assert request.url.params["mode"] == "advanced"
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, stream=stream)

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    with TestClient(gateway.app) as client:
        response = client.post("/api/analyze?mode=advanced", files={"file": ("image", image_bytes())})
    messages = [json.loads(line) for line in response.iter_lines()]
    assert response.status_code == 200 and response.headers["content-type"].startswith("application/x-ndjson")
    assert messages[0]["type"] == "progress"
    assert messages[-1]["type"] == ("error" if fail else "result")
    assert "private" not in response.text and stream.closed


@pytest.mark.parametrize("kind,status", [("busy", 429), ("offline", 503), ("timeout", 504), ("invalid", 502)])
def test_gateway_advanced_errors_before_stream(monkeypatch, kind, status):
    def respond(request):
        if kind == "offline":
            raise httpx.ConnectError("offline", request=request)
        if kind == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if kind == "invalid":
            return httpx.Response(200, text="not a stream")
        return httpx.Response(429, json={"detail": "busy"}, headers={"Retry-After": "2"})

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    with TestClient(gateway.app) as client:
        response = client.post("/api/analyze?mode=advanced", files={"file": ("image", image_bytes())})
    assert response.status_code == status and "detail" in response.json()
    if kind == "busy":
        assert response.headers["retry-after"] == "2"


def test_gateway_disconnect_closes_upstream(monkeypatch):
    stream = ProgressStream()

    async def scenario():
        async with httpx.AsyncClient(base_url="http://inference", transport=httpx.MockTransport(
                lambda request: httpx.Response(200, headers={"content-type": "application/x-ndjson"},
                                              stream=stream))) as client:
            monkeypatch.setattr(gateway.app.state, "inference", client)
            response = await gateway.forward_advanced(image_bytes())
            assert json.loads(await anext(response.body_iterator))["type"] == "progress"
            await response.body_iterator.aclose()
            assert stream.closed

    asyncio.run(scenario())
