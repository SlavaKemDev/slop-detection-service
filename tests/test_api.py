import base64
import io
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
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
    edit_source_model_name = "test-edit-source"
    edit_source_checkpoint_sha256 = "test-edit-source-sha"
    edit_source_classes = ["ps", "flux1dev", "flux1filldev", "non-ai"]

    def predict(self, image):
        mask = np.zeros((image.height, image.width), np.uint8)
        mask[4:8, 10:16] = 255
        return SimpleNamespace(mask=mask, inference_ms=12.5, roi=None,
                               edit_source=dict(label="flux1dev", class_id=1, confidence=0.79,
                                                probabilities={"ps": 0.1, "flux1dev": 0.79,
                                                               "flux1filldev": 0.07, "non-ai": 0.04}))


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
    assert body["roi"] is None
    assert body["edit_source"] == dict(label="flux1dev", class_id=1, confidence=0.79,
                                       probabilities={"ps": 0.1, "flux1dev": 0.79,
                                                      "flux1filldev": 0.07, "non-ai": 0.04})
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["cache-control"] == "no-store"
    mask = Image.open(io.BytesIO(base64.b64decode(body["mask_base64"])))
    overlay = Image.open(io.BytesIO(base64.b64decode(body["overlay_base64"])))
    assert mask.mode == "L" and mask.size == overlay.size == (40, 24)
    assert set(np.unique(mask)) == {0, 255}
    np.testing.assert_array_equal(np.asarray(overlay)[0, 0], [171, 205, 238])


@pytest.mark.parametrize("positive_pixels,label,manipulated", [
    (0, "ps", False),
    (1, "ps", True),
    (99, "ps", True),
    (100, "ps", True),
    (101, "ps", True),
    (999, "ps", True),
    (1000, "ps", True),
    (1001, "ps", True),
    (5000, "ps", True),
    (0, "non-ai", False),
    (1, "non-ai", True),
    (99, "non-ai", True),
    (100, "non-ai", True),
    (101, "non-ai", True),
    (999, "non-ai", True),
    (1000, "non-ai", True),
    (1001, "non-ai", True),
    (5000, "non-ai", True),
    (99, "flux1dev", True),
    (100, "flux1dev", True),
    (101, "flux1filldev", True),
    (0, None, False),
    (1, None, True),
    (99, None, True),
    (100, None, True),
    (99, "unknown", True),
    (100, "unknown", True),
])
def test_verdict_uses_nonempty_mask_and_source_without_area_thresholds(
        positive_pixels, label, manipulated):
    image = Image.new("RGB", (100, 100), "#abcdee")
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask.flat[:positive_pixels] = 255
    edit_source = None if label is None else dict(label=label)
    prediction = SimpleNamespace(mask=mask, inference_ms=12.5, roi=None, edit_source=edit_source)

    body = worker.prediction_result(image, prediction, Detector())

    assert body["manipulated"] is manipulated
    assert body["area_fraction"] == positive_pixels / 10000
    assert body["edit_source"] == edit_source
    decoded_mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["mask_base64"]))))
    np.testing.assert_array_equal(decoded_mask, mask)
    overlay = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["overlay_base64"]))))
    changed_pixels = np.any(overlay != np.asarray(image), axis=2)
    np.testing.assert_array_equal(changed_pixels, mask != 0)
    assert np.count_nonzero(decoded_mask) == positive_pixels


@pytest.mark.parametrize("orientation", [1, 6])
def test_roi_metadata_uses_raw_coordinates_without_changing_pngs(orientation):
    image = Image.new("RGB", (512, 448), "#abcdee")
    image.getexif()[274] = orientation
    mask = np.zeros((448, 512), dtype=np.uint8)
    mask[10:15, 20:27] = 255
    without_roi = worker.prediction_result(
        image, SimpleNamespace(mask=mask, inference_ms=12.5, roi=None, edit_source=None), Detector())
    with_roi = worker.prediction_result(
        image, SimpleNamespace(mask=mask, inference_ms=12.5, roi=(64, 32, 384, 384), edit_source=None), Detector())

    assert without_roi["roi"] is None
    assert with_roi["roi"] == dict(x=64, y=32, width=384, height=384)
    assert (with_roi["width"], with_roi["height"]) == (512, 448)
    for name in ("mask_base64", "overlay_base64", "original_base64"):
        assert with_roi[name] == without_roi[name]
    decoded_mask = Image.open(io.BytesIO(base64.b64decode(with_roi["mask_base64"])))
    np.testing.assert_array_equal(np.asarray(decoded_mask), mask)
    assert decoded_mask.mode == "L" and decoded_mask.size == image.size
    if orientation != 1:
        preview = Image.open(io.BytesIO(base64.b64decode(with_roi["original_base64"])))
        assert preview.size == image.size and not preview.getexif().get(274)


@pytest.mark.parametrize("payload,status", [(b"not an image", 422), (b"", 422),
                                                (image_bytes("GIF"), 415),
                                                (b"x" * (MAX_UPLOAD + 1), 413)],
                         ids=["invalid", "empty", "unsupported", "oversize"])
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


def test_busy_model_and_health(worker_client):
    assert worker.app.state.lock.acquire(False)
    try:
        health = worker_client.get("/health")
        assert health.status_code == 200
        assert health.json()["edit_source_checkpoint_sha256"] == "test-edit-source-sha"
        assert health.json()["edit_source_classes"] == Detector.edit_source_classes
        response = worker_client.post("/analyze", files={"file": ("image", image_bytes())})
        assert response.status_code == 429
        assert response.headers["retry-after"] == "2"
    finally:
        worker.app.state.lock.release()


def test_inference_failure_hides_backend_details_and_releases_lock(monkeypatch, worker_client):
    def fail(image):
        raise RuntimeError("private backend details")

    monkeypatch.setattr(worker.app.state.detector, "predict", fail)
    response = worker_client.post("/analyze", files={"file": ("image", image_bytes())})
    assert response.status_code == 500
    assert "detail" in response.json() and "private" not in response.text
    assert not worker.app.state.lock.locked()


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
        return httpx.Response(429 if mode == "busy" else 200, json={"status": mode},
                              headers={"Retry-After": "2"} if mode == "busy" else {})

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    with TestClient(gateway.app) as client:
        assert client.get("/api/health").status_code == status
        response = client.post("/api/analyze", files={"file": ("image", image_bytes())})
        assert response.status_code == status
        if mode == "busy":
            assert response.headers["retry-after"] == "2"


def test_gateway_forwards_mask_roi_and_edit_source_together(monkeypatch):
    expected = dict(manipulated=True, area_fraction=0.125, width=40, height=24,
                    mask_base64="mask", overlay_base64="overlay", original_base64=None,
                    roi=dict(x=0, y=0, width=40, height=24),
                    edit_source=dict(label="flux1filldev", class_id=2, confidence=0.7923,
                                     probabilities={"ps": 0.05, "flux1dev": 0.1,
                                                    "flux1filldev": 0.7923, "non-ai": 0.0577}))

    def respond(request):
        assert request.method == "POST" and request.url.path == "/analyze"
        assert not request.url.query
        return httpx.Response(200, json=expected)

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    with TestClient(gateway.app) as client:
        response = client.post("/api/analyze", files={"file": ("image", image_bytes())})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == expected


def test_mode_is_not_part_of_public_api():
    parameters = gateway.app.openapi()["paths"]["/api/analyze"]["post"].get("parameters", [])
    assert not any(parameter["name"] == "mode" for parameter in parameters)


def test_region_metadata_does_not_drop_small_or_distant_components():
    mask = np.zeros((32, 32), dtype=bool)
    mask[::3, ::3] = True
    before = mask.copy()
    meta = worker.mask_regions(mask)
    assert meta["region_count"] == 121
    assert len(meta["regions"]) == 50 and meta["regions_truncated"]
    assert meta["findings_bounds"] == dict(x=0, y=0, width=31, height=31)
    np.testing.assert_array_equal(mask, before)
    empty = worker.mask_regions(np.zeros_like(mask))
    assert empty["region_count"] == 0 and empty["findings_bounds"] is None


@pytest.mark.parametrize("empty_view,status", [(True, "unavailable"), (False, "disagrees")])
def test_classifier_does_not_suppress_segmentation(empty_view, status):
    mask = np.zeros((24, 40), dtype=np.uint8)
    mask[1, 1] = 255
    prediction = SimpleNamespace(mask=mask, inference_ms=1, roi=None,
                                 edit_source=dict(label="non-ai", empty_view=empty_view))
    body = worker.prediction_result(Image.new("RGB", (40, 24)), prediction, Detector())
    assert body["manipulated"] is True
    assert body["attribution_status"] == status
    assert body["regions"] == [dict(x=1, y=1, width=1, height=1, pixels=1)]
