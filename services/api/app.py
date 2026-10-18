"""Public API; the model and user images never persist in this process."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import anyio
import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from services.common.http import UploadLimit, read_upload


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(
        base_url=os.environ.get("INFERENCE_URL", "http://127.0.0.1:8001"),
        timeout=httpx.Timeout(180, connect=3), trust_env=False,
    ) as client:
        app.state.inference = client
        yield


app = FastAPI(title="SlopTrace · API", version="0.1.0", lifespan=lifespan)
app.add_middleware(UploadLimit)


async def forward(method: str, path: str, **kwargs):
    try:
        response = await app.state.inference.request(method, path, **kwargs)
    except httpx.TimeoutException:
        raise HTTPException(504, "Проверка заняла слишком много времени. Попробуйте ещё раз.")
    except httpx.RequestError:
        raise HTTPException(503, "Модель пока недоступна. Проверьте запуск inference-сервиса.")
    return json_response(response)


def json_response(response):
    try:
        payload = response.json()
    except ValueError:
        raise HTTPException(502, "Inference-сервис вернул некорректный ответ.")
    headers = {"Retry-After": response.headers["Retry-After"]} if "Retry-After" in response.headers else {}
    return JSONResponse(payload, status_code=response.status_code, headers=headers)


async def forward_advanced(data: bytes):
    client = app.state.inference
    request = client.build_request("POST", "/analyze", params={"mode": "advanced"},
                                   files={"file": ("image", data, "application/octet-stream")})
    try:
        response = await client.send(request, stream=True)
    except httpx.TimeoutException:
        raise HTTPException(504, "Проверка заняла слишком много времени. Попробуйте ещё раз.")
    except httpx.RequestError:
        raise HTTPException(503, "Модель пока недоступна. Проверьте запуск inference-сервиса.")
    if response.status_code != 200:
        try:
            await response.aread()
            return json_response(response)
        except httpx.TimeoutException:
            raise HTTPException(504, "Проверка заняла слишком много времени. Попробуйте ещё раз.")
        except httpx.RequestError:
            raise HTTPException(503, "Модель пока недоступна. Проверьте запуск inference-сервиса.")
        finally:
            await response.aclose()
    if response.headers.get("content-type", "").split(";", 1)[0] != "application/x-ndjson":
        await response.aclose()
        raise HTTPException(502, "Inference-сервис вернул некорректный ответ.")

    async def content():
        try:
            async for chunk in response.aiter_bytes():
                yield chunk
        except httpx.RequestError:
            yield json.dumps(dict(type="error", detail="Прервано соединение с моделью. Повторите проверку."),
                             ensure_ascii=False) + "\n"
        finally:
            with anyio.CancelScope(shield=True):
                await response.aclose()

    return StreamingResponse(content(), media_type="application/x-ndjson",
                             background=BackgroundTask(response.aclose))


@app.get("/api/health")
async def health():
    return await forward("GET", "/health")


@app.post("/api/analyze")
async def analyze(file: UploadFile, mode: Literal["normal", "advanced"] = "normal"):
    data = await read_upload(file)
    if mode == "advanced":
        return await forward_advanced(data)
    return await forward("POST", "/analyze", files={"file": ("image", data, "application/octet-stream")})


frontend = Path(__file__).resolve().parents[1] / "web/frontend"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="ui")
