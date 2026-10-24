"""Internal model service: one loaded A/B pipeline, one prediction at a time."""

import base64
import io
import logging
import os
import threading
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import cv2
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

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
    # Localization and optional attribution answer different questions. The classifier
    # must never hide the mask, especially when it received no usable B-ROI pixels.
    manipulated = bool(selected.any())
    attribution = prediction.edit_source or {}
    attribution_status = ("unavailable" if not attribution or attribution.get("empty_view")
                          else "disagrees" if manipulated and attribution.get("label") == "non-ai"
                          else "estimated" if attribution.get("label") in {"ps", "flux1dev", "flux1filldev", "non-ai"}
                          else "unavailable")
    overlay = np.array(image)
    overlay[selected] = np.round(overlay[selected] * 0.5 + np.array([59, 130, 246]) * 0.5).astype(np.uint8)
    return dict(
        manipulated=manipulated, area_fraction=area_fraction,
        width=image.width, height=image.height, inference_ms=round(prediction.inference_ms, 1),
        device=detector.device, model=detector.model_name, edit_source=prediction.edit_source,
        attribution_status=attribution_status,
        edit_source_model=getattr(detector, "edit_source_model_name", None),
        checkpoint_sha256=getattr(detector, "checkpoint_sha256", None),
        **mask_regions(selected),
        roi=(dict(zip(("x", "y", "width", "height"), prediction.roi))
             if prediction.roi is not None else None),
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


@asynccontextmanager
async def lifespan(app):
    from .detector import Detector

    models = Path(__file__).resolve().parent / "models"
    app.state.detector = Detector(Path(os.environ.get("MODEL_PATH", models / "A.pth")),
                                  os.environ.get("DEVICE", "auto"),
                                  classifier_checkpoint=Path(os.environ.get(
                                      "EDIT_SOURCE_MODEL_PATH", models / "edit_source/best.pth")))
    app.state.lock = threading.Lock()
    yield


app = FastAPI(title="NonSlop - Inference", version="0.1.0", lifespan=lifespan)
app.add_middleware(UploadLimit)


@app.get("/health")
async def health():
    detector = app.state.detector
    return dict(status="ok", device=detector.device, model=detector.model_name,
                precision=detector.precision, checkpoint_sha256=detector.checkpoint_sha256,
                edit_source_model=detector.edit_source_model_name,
                edit_source_checkpoint_sha256=detector.edit_source_checkpoint_sha256,
                edit_source_classes=detector.edit_source_classes)


@app.post("/analyze")
async def analyze(file: UploadFile):
    data = await read_upload(file)
    try:
        return await run_in_threadpool(analyze_image, data, app.state.detector, app.state.lock)
    except HTTPException:
        raise
    except Exception:
        log.exception("Inference failed")
        raise HTTPException(500, "Не удалось выполнить проверку. Попробуйте ещё раз.")
