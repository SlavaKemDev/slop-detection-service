"""Internal model service: one loaded A/B pipeline, one prediction at a time."""

import asyncio
import base64
import io
import json
import logging
import os
import threading
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.background import BackgroundTask

from services.common.http import UploadLimit, read_upload

MAX_PIXELS = 16_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
log = logging.getLogger(__name__)


def decode_image(data: bytes) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(415, "Поддерживаются JPEG, PNG и WebP.")
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(413, "Изображение должно содержать не более 16 мегапикселей.")
                if getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(415, "Загрузите статичное изображение без анимации.")
                return image.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Изображение должно содержать не более 16 мегапикселей.")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(422, "Не удалось прочитать изображение. Загрузите корректный JPEG, PNG или WebP.")


def png_base64(image: Image.Image) -> str:
    with io.BytesIO() as stream:
        image.save(stream, format="PNG")
        return base64.b64encode(stream.getvalue()).decode("ascii")


def acquire_model(lock):
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "Модель занята другой проверкой. Повторите через несколько секунд.",
                            headers={"Retry-After": "2"})


def prediction_result(image, prediction, detector) -> dict:
    mask = prediction.mask
    selected = mask != 0
    overlay = np.array(image)
    overlay[selected] = np.round(overlay[selected] * 0.5 + np.array([59, 130, 246]) * 0.5).astype(np.uint8)
    return dict(
        manipulated=bool(selected.any()), area_fraction=float(selected.mean()),
        width=image.width, height=image.height, inference_ms=round(prediction.inference_ms, 1),
        device=detector.device, model=detector.model_name,
        mask_base64=png_base64(Image.fromarray(mask)),
        overlay_base64=png_base64(Image.fromarray(overlay)),
        original_base64=(png_base64(Image.fromarray(np.asarray(image)))
                         if image.getexif().get(274, 1) != 1 else None),
    )


def analyze_image(data: bytes, detector, lock) -> dict:
    acquire_model(lock)
    try:
        image = decode_image(data)
        return prediction_result(image, detector.predict(image), detector)
    finally:
        lock.release()


def advanced_response(image, detector, lock):
    loop, messages = asyncio.get_running_loop(), asyncio.Queue()
    cancelled = threading.Event()

    def emit(message):
        try:
            loop.call_soon_threadsafe(messages.put_nowait, message)
        except RuntimeError:
            # The server may shut down while the current tile finishes.
            cancelled.set()

    def progress(completed, total):
        if not cancelled.is_set():
            emit(dict(type="progress", completed=completed, total=total,
                      percent=completed * 100 // total))

    def run():
        try:
            prediction = detector.predict(image, mode="advanced", progress=progress,
                                          cancelled=cancelled.is_set)
            if not cancelled.is_set():
                result = prediction_result(image, prediction, detector)
                emit(dict(type="result", result=dict(result, mode="advanced")))
        except Exception:
            if not cancelled.is_set():
                log.exception("Advanced inference failed")
                emit(dict(type="error", detail="Не удалось выполнить проверку. Попробуйте ещё раз."))
        finally:
            lock.release()
            emit(None)

    async def content():
        try:
            while (message := await messages.get()) is not None:
                yield json.dumps(message, ensure_ascii=False) + "\n"
        finally:
            cancelled.set()

    thread = threading.Thread(target=run, name="advanced-inference", daemon=True)
    try:
        thread.start()
    except BaseException:
        lock.release()
        raise
    return StreamingResponse(content(), media_type="application/x-ndjson",
                             background=BackgroundTask(cancelled.set))


@asynccontextmanager
async def lifespan(app):
    from .detector import Detector

    app.state.detector = Detector(Path(os.environ.get("MODEL_PATH", Path(__file__).resolve().parent / "models/A.pth")),
                                  os.environ.get("DEVICE", "auto"))
    app.state.lock = threading.Lock()
    yield


app = FastAPI(title="SlopTrace · Inference", version="0.1.0", lifespan=lifespan)
app.add_middleware(UploadLimit)


@app.get("/health")
async def health():
    detector = app.state.detector
    return dict(status="ok", device=detector.device, model=detector.model_name,
                precision=detector.precision, checkpoint_sha256=detector.checkpoint_sha256)


@app.post("/analyze")
async def analyze(file: UploadFile, mode: Literal["normal", "advanced"] = "normal"):
    data = await read_upload(file)
    try:
        if mode == "advanced":
            lock = app.state.lock
            acquire_model(lock)
            try:
                image = await run_in_threadpool(decode_image, data)
            except BaseException:
                lock.release()
                raise
            return advanced_response(image, app.state.detector, lock)
        return await run_in_threadpool(analyze_image, data, app.state.detector, app.state.lock)
    except HTTPException:
        raise
    except Exception:
        log.exception("Inference failed")
        raise HTTPException(500, "Не удалось выполнить проверку. Попробуйте ещё раз.")
