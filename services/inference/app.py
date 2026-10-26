"""Internal model service: one loaded A/B pipeline, one prediction at a time."""
import asyncio
import base64
import io
import json
import logging
import os
import re
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, Header, HTTPException, UploadFile
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from services.common.http import MAX_UPLOAD, UploadLimit
from services.common.explanation import describe_mask

MAX_PIXELS = 24_000_000
QUEUE_SIZE = 100
RESULT_TTL = 300
CLEANUP_INTERVAL = 1
MAX_RESULT_BYTES = 512 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
log = logging.getLogger(__name__)


def decode_image(data: bytes) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "MPO", "PNG", "WEBP"}:
                    raise HTTPException(415, "Поддерживаются JPEG, PNG и WebP.")
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(413, f"Изображение должно содержать не более {round(MAX_PIXELS / 1_000_000)} мегапикселей.")
                # HDR JPEGs are MPO: read the primary image, not the auxiliary gain map.
                if image.format != "MPO" and getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(415, "Загрузите статичное изображение без анимации.")
                return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, f"Изображение должно содержать не более {round(MAX_PIXELS / 1_000_000)} мегапикселей.")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(422, "Не удалось прочитать изображение. Загрузите корректный JPEG, PNG или WebP.")


def png_base64(image: Image.Image) -> str:
    with io.BytesIO() as stream:
        image.save(stream, format="PNG")
        return base64.b64encode(stream.getvalue()).decode("ascii")


def result_preview(image: Image.Image, mask: np.ndarray, roi) -> Image.Image:
    """Match the viewer defaults at a bounded size suitable for Telegram photos."""
    scale = min(1, 1600 / max(image.size))
    width, height = (max(1, round(side * scale)) for side in image.size)
    pixels = np.array(image.resize((width, height), Image.Resampling.LANCZOS))
    selected = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA) != 0
    pixels[selected] = np.round(pixels[selected] * 0.6 + np.array([230, 0, 169]) * 0.4).astype(np.uint8)
    selection = selected.astype(np.uint8)
    inner = cv2.erode(selection, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    edge = selection - inner
    pixels[cv2.dilate(edge, np.ones((3, 3), np.uint8)) != 0] = [20, 20, 20]
    pixels[edge != 0] = [230, 0, 169]
    preview = Image.fromarray(pixels)
    if roi is not None:
        x, y, box_width, box_height = roi
        left, top = x * width / image.width, y * height / image.height
        right, bottom = (x + box_width) * width / image.width, (y + box_height) * height / image.height
        points = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
        draw = ImageDraw.Draw(preview)
        traveled = 0
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            length = abs(x2 - x1) + abs(y2 - y1)
            if not length:
                continue
            offset = -(traveled % 12)
            while offset < length:
                start, end = max(0, offset), min(length, offset + 7)
                if end > start:
                    segment = [(x1 + (x2 - x1) * distance / length,
                                y1 + (y2 - y1) * distance / length) for distance in (start, end)]
                    draw.line(segment, fill="#332a14", width=3)
                    draw.line(segment, fill="#ffcf40", width=1)
                offset += 12
            traveled += length
    # Telegram photos allow an aspect ratio of at most 20:1.
    minimum_side = (max(width, height) + 19) // 20
    if min(width, height) < minimum_side:
        padded = Image.new("RGB", (max(width, minimum_side), max(height, minimum_side)), "white")
        padded.paste(preview, ((padded.width - width) // 2, (padded.height - height) // 2))
        return padded
    return preview


def mask_regions(selected: np.ndarray) -> dict:
    """Navigation metadata only: preserve every predicted pixel in the actual mask."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(selected.astype(np.uint8), connectivity=8)
    components = stats[1:]
    regions = []
    for index in np.argsort(-components[:, cv2.CC_STAT_AREA], kind="stable")[:50]:
        x, y, width, height, pixels = map(int, components[index])
        regions.append(dict(x=x, y=y, width=width, height=height, pixels=pixels))
    ys, xs = np.nonzero(selected)
    bounds = (dict(x=int(xs.min()), y=int(ys.min()), width=int(xs.max()-xs.min()+1),
                   height=int(ys.max()-ys.min()+1)) if xs.size else None)
    return dict(regions=regions, region_count=count-1, findings_bounds=bounds,
                regions_truncated=count-1 > len(regions))


def prediction_result(image, prediction, detector) -> dict:
    mask = prediction.mask
    selected = mask != 0
    area_fraction = float(selected.mean())
    region_metadata = mask_regions(selected)
    manipulated = area_fraction >= 0.01
    attribution = prediction.edit_source or {}
    attribution_status = ("unavailable" if not manipulated or not attribution or attribution.get("empty_view")
                          else "disagrees" if manipulated and attribution.get("label") == "non-ai"
                          else "estimated" if attribution.get("label") in {"ps", "flux1dev", "flux1filldev", "non-ai"}
                          else "unavailable")
    overlay = np.array(image)
    overlay[selected] = np.round(overlay[selected] * 0.5 + np.array([59, 130, 246]) * 0.5).astype(np.uint8)
    return {
        "manipulated": manipulated,
        "area_fraction": area_fraction,
        "width": image.width,
        "height": image.height,
        "inference_ms": round(prediction.inference_ms, 1),
        "device": detector.device,
        "model": detector.model_name,
        "edit_source": prediction.edit_source,
        "attribution_status": attribution_status,
        "edit_source_model": getattr(detector, "edit_source_model_name", None),
        "checkpoint_sha256": getattr(detector, "checkpoint_sha256", None),
        **region_metadata,
        "explanation": describe_mask(region_metadata, image.width, image.height, area_fraction),
        "roi": dict(zip(("x", "y", "width", "height"), prediction.roi)) if prediction.roi is not None else None,
        "mask_base64": png_base64(Image.fromarray(mask)),
        "overlay_base64": png_base64(Image.fromarray(overlay)),
        "preview_base64": png_base64(result_preview(image, mask, prediction.roi)),
        "original_base64": None,
    }


async def finish_thread(awaitable):
    # A cancelled HTTP request must not unlink an upload while its thread is still writing.
    task = asyncio.ensure_future(awaitable)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            cancelled = error
        except Exception:
            break
    if cancelled is not None:
        if not task.cancelled():
            task.exception()
        raise cancelled
    return task.result()


def save_input(source, path):
    size = 0
    with path.open("xb") as stream:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "Максимальный размер файла - 20 МБ.")
            stream.write(chunk)
    if not size:
        raise HTTPException(422, "Выберите непустое изображение.")
    return size


def process_job(input_path, result_path, detector):
    image = decode_image(input_path.read_bytes())
    result = prediction_result(image, detector.predict(image), detector)
    with result_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False)
    return result_path.stat().st_size


def remove_file(path):
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        log.exception("Cannot remove file %s", path)
        return False


async def cleanup_loop(app):
    while True:
        finished = sorted(
            ((job_id, job) for job_id, job in app.state.jobs.items()
             if job["status"] in {"done", "error"}),
            key=lambda item: item[1]["finished_at"],
        )
        count = len(finished)
        size = sum(job.get("result_size", 0) for _, job in finished)
        now = time.monotonic()
        for job_id, job in finished:
            if (now - job["finished_at"] < RESULT_TTL
                    and count <= QUEUE_SIZE and size <= MAX_RESULT_BYTES):
                break
            removed = await finish_thread(run_in_threadpool(
                remove_file, app.state.jobs_dir / job_id))
            removed_result = await finish_thread(run_in_threadpool(
                remove_file, app.state.jobs_dir / f"{job_id}.json"))
            if removed and removed_result:
                app.state.jobs.pop(job_id, None)
                count -= 1
                size -= job.get("result_size", 0)
        try:
            await asyncio.wait_for(app.state.cleanup_event.wait(), CLEANUP_INTERVAL)
        except asyncio.TimeoutError:
            pass
        app.state.cleanup_event.clear()


async def worker(app: FastAPI):
    while True:
        job_id = await app.state.queue.get()
        job = None
        try:
            if job_id is None:
                return
            app.state.dequeued_count += 1
            job = app.state.jobs.get(job_id)
            if job is None:
                log.warning("Job %s not found", job_id)
                continue
            input_path = app.state.jobs_dir / job_id
            result_path = app.state.jobs_dir / f"{job_id}.json"
            try:
                if not app.state.accepting:
                    raise HTTPException(503, "Сервис останавливается. Отправьте изображение повторно.")
                job["status"] = "running"
                size = await finish_thread(asyncio.get_running_loop().run_in_executor(
                    app.state.executor, process_job,
                    input_path, result_path, app.state.detector))
                job.update(status="done", result_path=result_path, result_size=size)
            except HTTPException as error:
                job.update(status="error", error=error.detail, error_status=error.status_code)
            except Exception:
                log.exception("Error processing job %s", job_id)
                job.update(status="error", error="Не удалось выполнить проверку.", error_status=500)
            finally:
                job["finished_at"] = time.monotonic()
                app.state.cleanup_event.set()
                if job["status"] == "error":
                    await finish_thread(run_in_threadpool(remove_file, result_path))
        finally:
            try:
                if job_id is not None:
                    await finish_thread(run_in_threadpool(
                        remove_file, app.state.jobs_dir / job_id))
            finally:
                if job_id is not None:
                    app.state.inflight -= 1
                if job is not None:
                    app.state.telegram_pending.discard(job.get("telegram_user"))
                app.state.queue.task_done()


@asynccontextmanager
async def lifespan(app):
    from .detector import Detector

    app.state.jobs_dir = Path(os.environ.get("JOBS_DIR", "/data/jobs"))
    app.state.jobs_dir.mkdir(parents=True, exist_ok=True)
    # shortcut: jobs belong to one inference process; use persistent coordination before adding replicas.
    for path in app.state.jobs_dir.iterdir():
        if re.fullmatch(r"[0-9a-f]{32}(?:\.json)?", path.name) and path.is_file():
            remove_file(path)
    app.state.jobs = {}
    app.state.queue = asyncio.Queue(maxsize=QUEUE_SIZE)
    app.state.enqueued_count = 0
    app.state.dequeued_count = 0
    app.state.inflight = 0
    app.state.telegram_pending = set()
    app.state.submitting = set()
    app.state.accepting = True
    app.state.cleanup_event = asyncio.Event()
    app.state.executor = ThreadPoolExecutor(max_workers=1)
    app.state.cleaner = asyncio.create_task(cleanup_loop(app))
    app.state.worker = asyncio.create_task(worker(app))
    try:
        models = Path(__file__).resolve().parent / "models"
        app.state.detector = await finish_thread(asyncio.get_running_loop().run_in_executor(
            app.state.executor,
            partial(Detector, Path(os.environ.get("MODEL_PATH", models / "A.pth")),
                    os.environ.get("DEVICE", "auto"),
                    classifier_checkpoint=Path(os.environ.get(
                        "EDIT_SOURCE_MODEL_PATH", models / "edit_source/best.joblib")))))
        yield
    finally:
        app.state.accepting = False
        if app.state.submitting:
            await asyncio.gather(*app.state.submitting, return_exceptions=True)
        try:
            if not app.state.worker.done():
                await app.state.queue.put(None)
            await app.state.worker
        finally:
            app.state.cleaner.cancel()
            try:
                await app.state.cleaner
            except asyncio.CancelledError:
                pass
            finally:
                app.state.executor.shutdown(wait=True)


app = FastAPI(title="Non Slop - Inference", version="0.1.0", lifespan=lifespan)
app.add_middleware(UploadLimit)


@app.get("/health")
async def health():
    if not app.state.accepting or app.state.worker.done() or app.state.cleaner.done():
        raise HTTPException(503, "Обработчик недоступен.")
    detector = app.state.detector
    return {
        "status": "ok",
        "device": detector.device,
        "model": detector.model_name,
        "precision": detector.precision,
        "checkpoint_sha256": detector.checkpoint_sha256,
        "edit_source_model": detector.edit_source_model_name,
        "edit_source_checkpoint_sha256": detector.edit_source_checkpoint_sha256,
        "edit_source_classes": detector.edit_source_classes
    }


@app.post("/analyze", status_code=202)
async def analyze(file: UploadFile, telegram_user: Annotated[str | None, Header(
        alias="X-Telegram-User", pattern=r"^(user|chat):-?[0-9]+$", max_length=64)] = None):
    if not app.state.accepting or app.state.worker.done() or app.state.cleaner.done():
        await file.close()
        raise HTTPException(503, "Обработчик недоступен.")
    if telegram_user is not None and telegram_user in app.state.telegram_pending:
        await file.close()
        raise HTTPException(429, "Ваше изображение уже в очереди или обрабатывается. Дождитесь результата.")
    if app.state.inflight >= QUEUE_SIZE:
        await file.close()
        raise HTTPException(429, "Очередь заполнена. Повторите позже.", headers={"Retry-After": "2"})
    if (len(app.state.jobs) >= QUEUE_SIZE * 2
            or sum(job.get("result_size", 0) for job in app.state.jobs.values()) >= MAX_RESULT_BYTES):
        await file.close()
        raise HTTPException(503, "Хранилище результатов заполнено. Повторите позже.")

    app.state.inflight += 1
    if telegram_user is not None:
        app.state.telegram_pending.add(telegram_user)
    submitting = asyncio.current_task()
    app.state.submitting.add(submitting)
    job_id = uuid.uuid4().hex
    input_path = app.state.jobs_dir / job_id
    enqueued = False
    try:
        size = await finish_thread(run_in_threadpool(save_input, file.file, input_path))
        app.state.jobs[job_id] = {
            "status": "pending",
            "ticket": app.state.enqueued_count + 1,
            "file_name": file.filename,
            "file_size": size,
            "telegram_user": telegram_user,
        }
        app.state.queue.put_nowait(job_id)
        app.state.enqueued_count += 1
        enqueued = True
        return {"job_id": job_id}
    except asyncio.QueueFull:
        raise HTTPException(429, "Очередь заполнена. Повторите позже.", headers={"Retry-After": "2"})
    except OSError:
        log.exception("Cannot save upload %s", job_id)
        raise HTTPException(503, "Не удалось сохранить изображение. Повторите позже.")
    finally:
        try:
            if not enqueued:
                app.state.jobs.pop(job_id, None)
                await finish_thread(run_in_threadpool(remove_file, input_path))
        finally:
            if not enqueued:
                app.state.inflight -= 1
                app.state.telegram_pending.discard(telegram_user)
            app.state.submitting.discard(submitting)
            await file.close()


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Задание не найдено.")

    response = {"job_id": job_id, "status": job["status"], "queue_position": None, "queue_ahead": None}

    if job["status"] == "pending":
        response["queue_position"] = job["ticket"] - app.state.dequeued_count
        response["queue_ahead"] = sum(
            other["ticket"] < job["ticket"] for other in app.state.jobs.values()
            if other["status"] in {"pending", "running"})
    elif job["status"] == "running":
        response["queue_position"] = 0
        response["queue_ahead"] = 0
    elif job["status"] == "done":
        try:
            payload = await run_in_threadpool(job["result_path"].read_text, encoding="utf-8")
            response["result"] = await run_in_threadpool(json.loads, payload)
        except FileNotFoundError:
            raise HTTPException(410, "Результат больше недоступен.")
    elif job["status"] == "error":
        response["error"] = job["error"]
        response["error_status"] = job["error_status"]

    return response
