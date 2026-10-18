"""Shared upload bounds, enforced before multipart parsing as well as after it."""

from fastapi import HTTPException, UploadFile
from starlette.responses import JSONResponse

MAX_UPLOAD = 20 * 1024 * 1024
MAX_BODY = MAX_UPLOAD + 1024 * 1024


class UploadLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError
        except ValueError:
            return await JSONResponse({"detail": "Некорректный Content-Length."}, 400)(scope, receive, send)
        if length > MAX_BODY:
            return await JSONResponse({"detail": "Максимальный размер файла — 20 МБ."}, 413)(scope, receive, send)
        consumed = 0

        async def limited_receive():
            nonlocal consumed
            message = await receive()
            consumed += len(message.get("body", b""))
            if consumed > MAX_BODY:
                raise HTTPException(413, "Максимальный размер файла — 20 МБ.")
            return message

        async def private_send(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], (b"cache-control", b"no-store")]
            await send(message)

        await self.app(scope, limited_receive, private_send)


async def read_upload(file: UploadFile) -> bytes:
    try:
        data = await file.read(MAX_UPLOAD + 1)
    finally:
        await file.close()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Максимальный размер файла — 20 МБ.")
    if not data:
        raise HTTPException(422, "Выберите непустое изображение.")
    return data
