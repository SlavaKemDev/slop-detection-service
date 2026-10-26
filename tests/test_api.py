import asyncio
import base64
import io
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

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
def worker_app(monkeypatch, tmp_path):
    detector = Detector()
    worker.app.state.detector = detector
    module = ModuleType("services.inference.detector")
    module.Detector = lambda *args, **kwargs: detector
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("JOBS_DIR", str(tmp_path))
    monkeypatch.setattr(worker, "QUEUE_SIZE", 2)
    # Exercise queue startup and shutdown without loading production weights.
    monkeypatch.setattr(worker.app.router, "lifespan_context", worker.lifespan)
    return worker.app


@pytest.fixture
def worker_client(worker_app):
    with TestClient(worker_app) as client:
        yield client


def wait_job(client, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200, response.text
        if response.json()["status"] in {"done", "error"}:
            return response
        time.sleep(0.01)
    pytest.fail(f"Job {job_id} did not finish")


def submit(client, payload=None, filename="image.png", telegram_user=None):
    headers = {"X-Telegram-User": telegram_user} if telegram_user is not None else {}
    response = client.post("/analyze", headers=headers,
                           files={"file": (filename, image_bytes() if payload is None else payload)})
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def test_worker_returns_binary_native_mask_and_overlay(worker_client):
    response = wait_job(worker_client, submit(worker_client))
    assert response.json()["queue_position"] is None
    assert response.json()["queue_ahead"] is None
    body = response.json()["result"]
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
    preview = Image.open(io.BytesIO(base64.b64decode(body["preview_base64"])))
    assert mask.mode == "L" and mask.size == overlay.size == (40, 24)
    assert preview.mode == "RGB" and preview.size == (40, 24)
    assert set(np.unique(mask)) == {0, 255}
    np.testing.assert_array_equal(np.asarray(overlay)[0, 0], [171, 205, 238])


@pytest.mark.parametrize("positive_pixels,label,manipulated", [
    (0, "ps", False),
    (1, "ps", False),
    (99, "ps", False),
    (100, "ps", True),
    (101, "ps", True),
    (999, "ps", True),
    (1000, "ps", True),
    (1001, "ps", True),
    (5000, "ps", True),
    (0, "non-ai", False),
    (1, "non-ai", False),
    (99, "non-ai", False),
    (100, "non-ai", True),
    (101, "non-ai", True),
    (999, "non-ai", True),
    (1000, "non-ai", True),
    (1001, "non-ai", True),
    (5000, "non-ai", True),
    (99, "flux1dev", False),
    (100, "flux1dev", True),
    (101, "flux1filldev", True),
    (0, None, False),
    (1, None, False),
    (99, None, False),
    (100, None, True),
    (99, "unknown", False),
    (100, "unknown", True),
])
def test_verdict_uses_one_percent_cutoff_independently_of_source(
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


def test_roi_metadata_uses_image_coordinates_without_changing_pngs():
    image = Image.new("RGB", (512, 448), "#abcdee")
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
    assert with_roi["preview_base64"] != without_roi["preview_base64"]


def test_preview_matches_viewer_fill_outline_and_dashed_roi_without_changing_inputs():
    image = Image.new("RGB", (100, 80), "white")
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[20:40, 20:40] = 255
    original_mask = mask.copy()

    preview = worker.result_preview(image, mask, (50, 10, 40, 50))

    assert preview.getpixel((5, 5)) == (255, 255, 255)
    np.testing.assert_allclose(preview.getpixel((30, 30)), [245, 153, 221], atol=1)
    assert preview.getpixel((20, 30)) == (230, 0, 169)
    assert preview.getpixel((19, 30)) == (20, 20, 20)
    assert preview.getpixel((18, 30)) == (255, 255, 255)
    assert preview.getpixel((52, 10)) == (255, 207, 64)
    assert preview.getpixel((52, 9)) == (51, 42, 20)
    assert preview.getpixel((59, 10)) == (255, 255, 255)
    assert image.getpixel((30, 30)) == (255, 255, 255)
    np.testing.assert_array_equal(mask, original_mask)
    assert worker.result_preview(image, mask, None).getpixel((52, 10)) == (255, 255, 255)


def test_preview_downscales_image_mask_and_roi_together():
    image = Image.new("RGB", (3200, 320), "white")
    mask = np.zeros((320, 3200), dtype=np.uint8)
    mask[80:240, 800:1600] = 255

    preview = worker.result_preview(image, mask, (1800, 64, 800, 128))

    assert preview.size == (1600, 160)
    np.testing.assert_allclose(preview.getpixel((600, 80)), [245, 153, 221], atol=1)
    assert preview.getpixel((400, 80)) == (230, 0, 169)
    assert preview.getpixel((399, 80)) == (20, 20, 20)
    assert preview.getpixel((902, 32)) == (255, 207, 64)
    assert preview.getpixel((909, 32)) == (255, 255, 255)


@pytest.mark.parametrize("size", [(3200, 16), (16, 3200)])
def test_preview_pads_extreme_aspect_ratios_for_telegram(size):
    image = Image.new("RGB", size, "#abcdee")
    mask = np.zeros((image.height, image.width), dtype=np.uint8)

    preview = worker.result_preview(image, mask, None)

    assert max(preview.size) == 1600
    assert min(preview.size) == 80
    assert preview.getpixel((0, 0)) == (255, 255, 255)
    assert preview.getpixel((preview.width // 2, preview.height // 2)) == (171, 205, 238)


def test_preview_png_fits_telegram_photo_size_limit_for_noisy_image():
    pixels = np.random.default_rng(123).integers(0, 256, size=(1601, 1601, 3), dtype=np.uint8)
    preview = worker.result_preview(Image.fromarray(pixels), np.zeros((1601, 1601), np.uint8), None)
    encoded = worker.png_base64(preview)

    assert preview.mode == "RGB" and preview.size == (1600, 1600)
    assert len(base64.b64decode(encoded)) < 10_000_000


@pytest.mark.parametrize("payload,status", [(b"not an image", 422), (b"", 422),
                                                (image_bytes("GIF"), 415),
                                                (b"x" * (MAX_UPLOAD + 1), 413)],
                         ids=["invalid", "empty", "unsupported", "oversize"])
def test_reject_invalid_upload(worker_client, payload, status):
    response = worker_client.post("/analyze", files={"file": ("image", payload)})
    if status == 413 or not payload:
        assert response.status_code == status
    else:
        assert response.status_code == 202
        job = wait_job(worker_client, response.json()["job_id"]).json()
        assert job["status"] == "error"
        assert job["error_status"] == status


def test_reject_large_dimensions(monkeypatch):
    monkeypatch.setattr(worker, "MAX_PIXELS", 12)
    with pytest.raises(HTTPException) as error:
        worker.decode_image(image_bytes(size=(5, 3)))
    assert error.value.status_code == 413


def test_iphone_photo_keeps_native_dimensions():
    with worker.decode_image(image_bytes("JPEG", size=(3672, 4896))) as image:
        assert image.size == (3672, 4896)
        assert image.mode == "RGB"


@pytest.mark.parametrize("height", [6000, 6001])
def test_24_megapixel_boundary(monkeypatch, height):
    assert worker.MAX_PIXELS == Image.MAX_IMAGE_PIXELS == 24_000_000
    image = SimpleNamespace(format="JPEG", width=4000, height=height,
                            convert=lambda mode: image)
    monkeypatch.setattr(Image, "open", lambda stream: nullcontext(image))
    monkeypatch.setattr(worker.ImageOps, "exif_transpose", lambda source: source)
    if height == 6000:
        assert worker.decode_image(b"header only") is image
    else:
        with pytest.raises(HTTPException) as error:
            worker.decode_image(b"header only")
        assert error.value.status_code == 413
        assert error.value.detail == "Изображение должно содержать не более 24 мегапикселей."


@pytest.mark.parametrize("pillow_limit", [12, 6])
def test_decompression_bomb_uses_current_pixel_limit(monkeypatch, pillow_limit):
    payload = image_bytes(size=(5, 3))
    monkeypatch.setattr(worker, "MAX_PIXELS", 3_000_000)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", pillow_limit)
    with pytest.raises(HTTPException) as error:
        worker.decode_image(payload)
    assert error.value.status_code == 413
    assert error.value.detail == "Изображение должно содержать не более 3 мегапикселей."


def test_reject_animated_webp(worker_client):
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(stream, "WEBP", save_all=True,
        append_images=[Image.new("RGB", (8, 8), "blue")], duration=100, loop=0)
    job = wait_job(worker_client, submit(worker_client, stream.getvalue(), "x.webp")).json()
    assert job["status"] == "error"
    assert job["error_status"] == 415


def test_mpo_jpeg_uses_oriented_primary_frame(worker_client):
    stream = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 24), "red").save(
        stream, "MPO", save_all=True,
        append_images=[Image.new("RGB", (20, 12), "blue")], exif=exif)
    with Image.open(io.BytesIO(stream.getvalue())) as image:
        assert image.format == "MPO" and image.n_frames == 2

    job = wait_job(worker_client, submit(worker_client, stream.getvalue(), "hdr.jpeg")).json()

    assert job["status"] == "done", job
    result = job["result"]
    assert (result["width"], result["height"]) == (24, 40)
    assert result["original_base64"] is None
    overlay = Image.open(io.BytesIO(base64.b64decode(result["overlay_base64"])))
    assert overlay.size == (24, 40)
    np.testing.assert_allclose(overlay.getpixel((0, 0)), [255, 0, 0], atol=2)


@pytest.mark.parametrize("orientation,size,top_left", [
    (1, (40, 24), (255, 0, 0)),
    (2, (40, 24), (0, 255, 0)),
    (3, (40, 24), (255, 255, 0)),
    (4, (40, 24), (0, 0, 255)),
    (5, (24, 40), (255, 0, 0)),
    (6, (24, 40), (0, 0, 255)),
    (7, (24, 40), (255, 255, 0)),
    (8, (24, 40), (0, 255, 0)),
])
def test_exif_orientation_matches_mask_and_overlay(worker_client, orientation, size, top_left):
    image = Image.new("RGB", (40, 24), "red")
    image.paste("lime", (20, 0, 40, 12))
    image.paste("blue", (0, 12, 20, 24))
    image.paste("yellow", (20, 12, 40, 24))
    exif = Image.Exif()
    exif[274] = orientation
    stream = io.BytesIO()
    image.save(stream, "PNG", exif=exif)
    result = wait_job(worker_client, submit(worker_client, stream.getvalue())).json()["result"]
    assert result["original_base64"] is None
    assert (result["width"], result["height"]) == size
    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_base64"])))
    overlay = Image.open(io.BytesIO(base64.b64decode(result["overlay_base64"])))
    preview = Image.open(io.BytesIO(base64.b64decode(result["preview_base64"])))
    assert mask.size == overlay.size == size
    assert preview.size == size and preview.getpixel((0, 0)) == top_left
    assert overlay.getpixel((0, 0)) == top_left
    assert not overlay.getexif().get(274)
    assert worker.decode_image(stream.getvalue()).getexif().get(274, 1) == 1


def test_health_and_unknown_job(worker_client):
    health = worker_client.get("/health")
    assert health.status_code == 200
    assert health.json()["edit_source_checkpoint_sha256"] == "test-edit-source-sha"
    assert health.json()["edit_source_classes"] == Detector.edit_source_classes
    assert worker_client.get("/jobs/" + "0" * 32).status_code == 404


def test_inference_failure_hides_backend_details_and_allows_next_job(monkeypatch, worker_client):
    def fail(image):
        raise RuntimeError("private backend details")

    detector = worker.app.state.detector
    monkeypatch.setattr(detector, "predict", fail)
    response = wait_job(worker_client, submit(worker_client))
    assert response.json()["status"] == "error"
    assert response.json()["error_status"] == 500
    assert response.json()["queue_position"] is None
    assert response.json()["queue_ahead"] is None
    assert "error" in response.json() and "private" not in response.text
    monkeypatch.setattr(detector, "predict", Detector().predict)
    assert wait_job(worker_client, submit(worker_client)).json()["status"] == "done"


def test_invalid_image_does_not_block_next_job(worker_client):
    assert wait_job(worker_client, submit(worker_client, b"bad", telegram_user="user:456")).json()["status"] == "error"
    worker_client.portal.call(worker.app.state.queue.join)
    assert not worker.app.state.telegram_pending
    assert wait_job(worker_client, submit(worker_client, telegram_user="user:456")).json()["status"] == "done"


def test_telegram_limit_covers_queued_and_running_jobs_without_bot_state(monkeypatch, worker_client):
    monkeypatch.setattr(worker, "QUEUE_SIZE", 3)
    entered, release = threading.Event(), threading.Event()

    def predict(image):
        entered.set()
        assert release.wait(5)
        return Detector().predict(image)

    monkeypatch.setattr(worker.app.state.detector, "predict", predict)
    first = submit(worker_client, telegram_user="user:456")
    try:
        assert entered.wait(2)
        second = submit(worker_client, telegram_user="chat:-10001")
        third = submit(worker_client, telegram_user="user:789")
        assert worker_client.get(f"/jobs/{first}").json()["status"] == "running"
        assert worker_client.get(f"/jobs/{second}").json()["status"] == "pending"
        # A fresh bot request only needs the same header; no bot process state is involved.
        for owner in ("user:456", "chat:-10001"):
            duplicate = worker_client.post("/analyze", headers={"X-Telegram-User": owner},
                                           files={"file": ("image.png", image_bytes())})
            assert duplicate.status_code == 429
            assert "уже в очереди" in duplicate.json()["detail"]
        assert worker.app.state.telegram_pending == {"user:456", "chat:-10001", "user:789"}
    finally:
        release.set()
    for job_id in (first, second, third):
        body = wait_job(worker_client, job_id).json()
        assert body["status"] == "done"
        assert "telegram_user" not in body
    worker_client.portal.call(worker.app.state.queue.join)
    assert not worker.app.state.telegram_pending
    assert wait_job(worker_client, submit(worker_client, telegram_user="user:456")).json()["status"] == "done"


def test_telegram_admission_reserves_before_upload_write(monkeypatch, worker_app):
    entered, release = threading.Event(), threading.Event()
    original = worker.save_input

    def slow_write(source, path):
        entered.set()
        assert release.wait(5)
        return original(source, path)

    monkeypatch.setattr(worker, "save_input", slow_write)

    async def check():
        async with worker.lifespan(worker_app):
            first = UploadFile(filename="first.png", file=io.BytesIO(image_bytes()))
            duplicate = UploadFile(filename="duplicate.png", file=io.BytesIO(image_bytes()))
            task = asyncio.create_task(worker.analyze(first, "user:456"))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                with pytest.raises(HTTPException) as error:
                    await worker.analyze(duplicate, "user:456")
                assert error.value.status_code == 429
                assert duplicate.file.closed
                assert worker_app.state.telegram_pending == {"user:456"}
            finally:
                release.set()
                await asyncio.wait_for(task, 3)
            await worker_app.state.queue.join()
            assert not worker_app.state.telegram_pending

    asyncio.run(check())


@pytest.mark.parametrize("earlier_status,expected", [
    (None, 0), ("pending", 1), ("running", 1), ("done", 0), ("error", 0),
])
def test_queue_ahead_counts_only_earlier_active_jobs(monkeypatch, earlier_status, expected):
    ticket = 1 if earlier_status is None else 2
    jobs = {"current": {"status": "pending", "ticket": ticket},
            "later": {"status": "pending", "ticket": ticket + 1}}
    if earlier_status is not None:
        jobs["earlier"] = {"status": earlier_status, "ticket": 1}
    monkeypatch.setattr(worker.app.state, "jobs", jobs, raising=False)
    monkeypatch.setattr(worker.app.state, "dequeued_count",
                        int(earlier_status not in {None, "pending"}), raising=False)

    response = asyncio.run(worker.get_job("current"))

    assert response["queue_ahead"] == expected
    assert response["queue_position"] == 1 + int(earlier_status == "pending")


def test_queue_limit_includes_running_job_and_processes_in_order(monkeypatch, worker_client):
    monkeypatch.setattr(worker, "QUEUE_SIZE", 3)
    entered, release = threading.Event(), threading.Event()
    second_entered, second_release = threading.Event(), threading.Event()
    calls = []

    def predict(image):
        calls.append(image.width)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        elif len(calls) == 2:
            second_entered.set()
            assert second_release.wait(5)
        return Detector().predict(image)

    monkeypatch.setattr(worker.app.state.detector, "predict", predict)
    original_put = worker.app.state.queue.put_nowait
    failed_enqueue = []

    def put(job_id):
        if not failed_enqueue:
            failed_enqueue.append(job_id)
            raise asyncio.QueueFull
        return original_put(job_id)

    monkeypatch.setattr(worker.app.state.queue, "put_nowait", put)
    rejected = worker_client.post("/analyze", headers={"X-Telegram-User": "user:456"},
                                  files={"file": ("rejected.png", image_bytes())})
    assert rejected.status_code == 429
    assert not worker.app.state.jobs
    assert not worker.app.state.telegram_pending
    first = submit(worker_client, image_bytes(size=(40, 24)))
    try:
        assert entered.wait(2)
        second = submit(worker_client, image_bytes(size=(41, 24)))
        third = submit(worker_client, image_bytes(size=(42, 24)))
        assert worker_client.get(f"/jobs/{first}").json()["queue_position"] == 0
        assert worker_client.get(f"/jobs/{first}").json()["queue_ahead"] == 0
        assert worker_client.get(f"/jobs/{second}").json()["status"] == "pending"
        assert worker_client.get(f"/jobs/{second}").json()["queue_position"] == 1
        assert worker_client.get(f"/jobs/{second}").json()["queue_ahead"] == 1
        assert worker_client.get(f"/jobs/{third}").json()["queue_position"] == 2
        assert worker_client.get(f"/jobs/{third}").json()["queue_ahead"] == 2
        rejected = worker_client.post("/analyze", files={"file": ("fourth.png", image_bytes())})
        assert rejected.status_code == 429
        assert rejected.headers["retry-after"] == "2"
        assert len(worker.app.state.jobs) == 3
        assert calls == [40]
        release.set()
        assert second_entered.wait(2)
        assert worker_client.get(f"/jobs/{first}").json()["queue_position"] is None
        assert worker_client.get(f"/jobs/{first}").json()["queue_ahead"] is None
        assert worker_client.get(f"/jobs/{second}").json()["queue_position"] == 0
        assert worker_client.get(f"/jobs/{second}").json()["queue_ahead"] == 0
        assert worker_client.get(f"/jobs/{third}").json()["queue_position"] == 1
        assert worker_client.get(f"/jobs/{third}").json()["queue_ahead"] == 1
    finally:
        release.set()
        second_release.set()
    assert wait_job(worker_client, first).json()["status"] == "done"
    assert wait_job(worker_client, second).json()["status"] == "done"
    assert wait_job(worker_client, third).json()["queue_position"] is None
    assert worker_client.get(f"/jobs/{third}").json()["queue_ahead"] is None
    assert calls == [40, 41, 42]


def test_finished_result_is_on_disk_without_input_or_payload_in_metadata(worker_client):
    job_id = submit(worker_client)
    assert wait_job(worker_client, job_id).json()["status"] == "done"
    worker_client.portal.call(worker.app.state.queue.join)
    job = worker.app.state.jobs[job_id]
    assert "result" not in job
    assert Path(job["result_path"]).is_file()
    assert not (worker.app.state.jobs_dir / job_id).exists()


def test_input_cleanup_failure_does_not_kill_worker(monkeypatch, worker_client):
    original = Path.unlink
    failed = []

    def fail_first_input(path, *args, **kwargs):
        if path.parent == worker.app.state.jobs_dir and len(path.name) == 32 and not failed:
            failed.append(path)
            raise PermissionError("private cleanup error")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_first_input)
    first = submit(worker_client)
    assert wait_job(worker_client, first).json()["status"] == "done"
    second = submit(worker_client)
    assert wait_job(worker_client, second).json()["status"] == "done"
    worker_client.portal.call(worker.app.state.queue.join)
    assert failed
    assert worker_client.get("/health").status_code == 200


def test_retained_results_have_a_count_limit(worker_client):
    job_ids = []
    for _ in range(3):
        job_id = submit(worker_client)
        assert wait_job(worker_client, job_id).json()["status"] == "done"
        worker_client.portal.call(worker.app.state.queue.join)
        job_ids.append(job_id)
    deadline = time.monotonic() + 2
    while len(worker.app.state.jobs) > worker.QUEUE_SIZE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(worker.app.state.jobs) <= worker.QUEUE_SIZE
    assert worker_client.get(f"/jobs/{job_ids[0]}").status_code in {404, 410}
    assert not (worker.app.state.jobs_dir / (job_ids[0] + ".json")).exists()


def test_retained_results_obey_byte_budget(monkeypatch, worker_app):
    monkeypatch.setattr(worker, "MAX_RESULT_BYTES", 1)
    written_sizes = []
    original = worker.process_job

    def process(*args):
        size = original(*args)
        written_sizes.append(size)
        return size

    monkeypatch.setattr(worker, "process_job", process)
    with TestClient(worker_app) as client:
        job_id = submit(client)
        client.portal.call(worker_app.state.queue.join)
        result_path = worker_app.state.jobs_dir / f"{job_id}.json"
        deadline = time.monotonic() + 2
        while (job_id in worker_app.state.jobs or result_path.exists()) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert written_sizes and written_sizes[0] > worker.MAX_RESULT_BYTES
        assert job_id not in worker_app.state.jobs
        assert not result_path.exists()
        assert client.get(f"/jobs/{job_id}").status_code in {404, 410}


def test_production_lifespan_loads_and_predicts_on_same_worker_thread(monkeypatch, worker_app):
    threads = {}

    class ThreadDetector(Detector):
        def __init__(self, *args, **kwargs):
            threads["load"] = threading.get_ident()

        def predict(self, image):
            threads["predict"] = threading.get_ident()
            return super().predict(image)

    module = ModuleType("services.inference.detector")
    module.Detector = ThreadDetector
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(worker_app.router, "lifespan_context", worker.lifespan)
    with TestClient(worker_app) as client:
        assert wait_job(client, submit(client)).json()["status"] == "done"
    assert threads["load"] == threads["predict"]
    assert threads["load"] != threading.get_ident()


@pytest.mark.parametrize("telegram_user", [None, "user:456"])
def test_failed_input_write_releases_admission_and_removes_partial_file(monkeypatch, worker_client, telegram_user):
    original = worker.save_input
    failed = []

    def fail_first_write(source, path):
        if not failed:
            failed.append(path)
            path.write_bytes(b"partial")
            raise OSError("private disk failure")
        return original(source, path)

    monkeypatch.setattr(worker, "save_input", fail_first_write)
    headers = {"X-Telegram-User": telegram_user} if telegram_user is not None else {}
    response = worker_client.post("/analyze", headers=headers, files={"file": ("image.png", image_bytes())})
    assert response.status_code == 503
    assert "private" not in response.text
    assert failed and not failed[0].exists()
    assert not worker.app.state.jobs
    assert worker.app.state.inflight == 0
    assert not worker.app.state.telegram_pending
    assert wait_job(worker_client, submit(worker_client, telegram_user=telegram_user)).json()["status"] == "done"


def test_finished_jobs_expire_while_worker_is_idle(monkeypatch, worker_app):
    monkeypatch.setattr(worker, "RESULT_TTL", 0.1)
    monkeypatch.setattr(worker, "CLEANUP_INTERVAL", 0.01)
    with TestClient(worker_app) as client:
        job_id = submit(client)
        assert wait_job(client, job_id).json()["status"] == "done"
        result_path = Path(worker_app.state.jobs[job_id]["result_path"])
        deadline = time.monotonic() + 2
        while job_id in worker_app.state.jobs and time.monotonic() < deadline:
            time.sleep(0.01)
        assert job_id not in worker_app.state.jobs
        assert not result_path.exists()
        assert client.get(f"/jobs/{job_id}").status_code in {404, 410}


def test_finished_job_expires_while_next_prediction_is_running(monkeypatch, worker_app):
    monkeypatch.setattr(worker, "RESULT_TTL", 0.2)
    monkeypatch.setattr(worker, "CLEANUP_INTERVAL", 0.01)
    entered, release = threading.Event(), threading.Event()

    def predict(image):
        if image.width == 41:
            entered.set()
            assert release.wait(5)
        return Detector().predict(image)

    monkeypatch.setattr(worker_app.state.detector, "predict", predict)
    with TestClient(worker_app) as client:
        first = submit(client)
        assert wait_job(client, first).json()["status"] == "done"
        result_path = worker_app.state.jobs_dir / f"{first}.json"
        second = submit(client, image_bytes(size=(41, 24)))
        try:
            assert entered.wait(2)
            deadline = time.monotonic() + 2
            while (first in worker_app.state.jobs or result_path.exists()) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert first not in worker_app.state.jobs
            assert not result_path.exists()
            assert worker_app.state.jobs[second]["status"] == "running"
        finally:
            release.set()
        assert wait_job(client, second).json()["status"] == "done"


def test_shutdown_finishes_active_and_rejects_queued_jobs(monkeypatch, worker_app):
    entered, release, exiting = threading.Event(), threading.Event(), threading.Event()
    job_ids = []
    calls = []

    def predict(image):
        calls.append(image.width)
        entered.set()
        assert release.wait(5)
        return Detector().predict(image)

    monkeypatch.setattr(worker_app.state.detector, "predict", predict)

    def run_client():
        with TestClient(worker_app) as client:
            job_ids.append(submit(client, telegram_user="user:456"))
            assert entered.wait(2)
            job_ids.append(submit(client, image_bytes(size=(41, 24)), telegram_user="user:789"))
            exiting.set()

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_client)
        try:
            assert exiting.wait(2)
            deadline = time.monotonic() + 2
            while worker_app.state.accepting and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not worker_app.state.accepting
            assert not future.done()
        finally:
            release.set()
        future.result(timeout=5)
    assert worker_app.state.worker.done()
    assert calls == [40]
    assert worker_app.state.jobs[job_ids[0]]["status"] == "done"
    assert worker_app.state.jobs[job_ids[1]]["status"] == "error"
    assert worker_app.state.jobs[job_ids[1]]["error_status"] == 503
    assert worker_app.state.inflight == 0
    assert not worker_app.state.telegram_pending
    assert not any((worker_app.state.jobs_dir / job_id).exists() for job_id in job_ids)


def test_startup_cleans_only_recognized_job_files(worker_app, tmp_path):
    stale = [tmp_path / ("a" * 32), tmp_path / ("b" * 32 + ".json")]
    for path in stale:
        path.write_bytes(b"old job")
    unrelated = tmp_path / "notes.txt"
    unrelated.write_bytes(b"keep this")
    with TestClient(worker_app):
        assert not any(path.exists() for path in stale)
        assert unrelated.read_bytes() == b"keep this"


@pytest.mark.parametrize("telegram_user", [None, "user:456"])
def test_cancelled_submit_waits_for_write_then_removes_file(monkeypatch, worker_app, telegram_user):
    entered, release = threading.Event(), threading.Event()
    original = worker.save_input

    def slow_write(source, path):
        entered.set()
        assert release.wait(5)
        return original(source, path)

    monkeypatch.setattr(worker, "save_input", slow_write)

    async def check():
        async with worker.lifespan(worker_app):
            upload = UploadFile(filename="image.png", file=io.BytesIO(image_bytes()))
            task = asyncio.create_task(worker.analyze(upload) if telegram_user is None
                                       else worker.analyze(upload, telegram_user))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            assert worker_app.state.inflight == 0
            assert not worker_app.state.telegram_pending
            assert not worker_app.state.jobs
            assert not list(worker_app.state.jobs_dir.iterdir())
            assert upload.file.closed

    asyncio.run(check())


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
        assert not request.url.query
        if request.method == "POST":
            assert request.url.path == "/analyze"
            return httpx.Response(202, json={"job_id": "a" * 32})
        assert request.method == "GET" and request.url.path == "/jobs/" + "a" * 32
        return httpx.Response(200, json={"job_id": "a" * 32, "status": "done", "queue_position": None,
                                        "queue_ahead": None,
                                        "result": expected})

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    with TestClient(gateway.app) as client:
        submitted = client.post("/api/analyze", files={"file": ("image", image_bytes())})
        assert submitted.status_code == 202
        assert submitted.json() == {"job_id": "a" * 32}
        response = client.get("/api/jobs/" + "a" * 32)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"job_id": "a" * 32, "status": "done", "queue_position": None,
                               "queue_ahead": None, "result": expected}


@pytest.mark.parametrize("telegram_user", [None, "user:456", "chat:-10001"])
def test_gateway_forwards_optional_telegram_owner(monkeypatch, telegram_user):
    requests = []

    def respond(request):
        requests.append(request)
        assert request.method == "POST" and request.url.path == "/analyze"
        assert request.headers.get("X-Telegram-User") == telegram_user
        return httpx.Response(202, json={"job_id": "a" * 32})

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    headers = {"X-Telegram-User": telegram_user} if telegram_user is not None else {}
    with TestClient(gateway.app) as client:
        response = client.post("/api/analyze", headers=headers, files={"file": ("image", image_bytes())})
    assert response.status_code == 202
    assert len(requests) == 1


@pytest.mark.parametrize("target", ["gateway", "worker"])
@pytest.mark.parametrize("telegram_user", ["456", "user:", "user:abc", "other:456", "user:" + "1" * 60])
def test_api_rejects_invalid_telegram_owner(monkeypatch, worker_app, target, telegram_user):
    def respond(request):
        pytest.fail("An invalid Telegram owner must not reach inference")

    original = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(respond)))
    app, path = (gateway.app, "/api/analyze") if target == "gateway" else (worker_app, "/analyze")
    with TestClient(app) as client:
        response = client.post(path, headers={"X-Telegram-User": telegram_user},
                               files={"file": ("image", image_bytes())})
    assert response.status_code == 422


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
def test_classifier_does_not_override_ai_verdict(empty_view, status):
    mask = np.zeros((24, 40), dtype=np.uint8)
    mask[1:3, 1:6] = 255
    prediction = SimpleNamespace(mask=mask, inference_ms=1, roi=None,
                                 edit_source=dict(label="non-ai", empty_view=empty_view))
    body = worker.prediction_result(Image.new("RGB", (40, 24)), prediction, Detector())
    assert body["manipulated"] is True
    assert body["attribution_status"] == status
    assert body["regions"] == [dict(x=1, y=1, width=5, height=2, pixels=10)]


def test_subthreshold_mask_is_genuine_even_with_dominant_ai_source():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask.flat[:99] = 255
    source = dict(label="flux1dev", probabilities={
        "ps": 0.01, "flux1dev": 0.97, "flux1filldev": 0.01, "non-ai": 0.01})
    prediction = SimpleNamespace(mask=mask, inference_ms=1, roi=None, edit_source=source)

    body = worker.prediction_result(Image.new("RGB", (100, 100)), prediction, Detector())

    assert body["manipulated"] is False
    assert body["area_fraction"] == 0.0099
    assert body["attribution_status"] == "unavailable"
    assert body["edit_source"] == source
    assert body["regions"] == [dict(x=0, y=0, width=99, height=1, pixels=99)]
