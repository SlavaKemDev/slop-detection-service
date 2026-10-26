"""Public API; the model and user images never persist in this process."""

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from services.common.http import UploadLimit, read_upload
from services.api.visual_description import router as description_router


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(
        base_url=os.environ.get("INFERENCE_URL", "http://127.0.0.1:8001"),
        timeout=httpx.Timeout(180, connect=3), trust_env=False,
    ) as client:
        app.state.inference = client
        yield


app = FastAPI(title="Non Slop - API", version="0.1.0", lifespan=lifespan)
app.add_middleware(UploadLimit)
app.include_router(description_router)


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


@app.get("/api/health")
async def health():
    return await forward("GET", "/health")


@app.get("/api/config")
async def config():
    try:
        response = await app.state.inference.get("http://bot:8002/info", timeout=1)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        payload = None
    username = payload.get("username") if isinstance(payload, dict) else None
    url = (f"https://t.me/{username}" if isinstance(username, str)
           and re.fullmatch(r"[A-Za-z0-9_]{5,32}", username) else None)
    return {"telegram_url": url}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    return await forward("GET", f"/jobs/{job_id}")


@app.post("/api/analyze")
async def analyze(file: UploadFile, telegram_user: Annotated[str | None, Header(
        alias="X-Telegram-User", pattern=r"^(user|chat):-?[0-9]+$", max_length=64)] = None):
    data = await read_upload(file)
    headers = {"X-Telegram-User": telegram_user} if telegram_user is not None else {}
    return await forward("POST", "/analyze", headers=headers,
                         files={"file": ("image", data, "application/octet-stream")})


frontend = Path(__file__).resolve().parents[1] / "web/frontend"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="ui")
