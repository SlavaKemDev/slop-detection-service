"""Telegram entry point; all image analysis stays in the existing API service."""

import asyncio
import io
import logging
import math
import os
import re

import httpx
from aiogram import Bot, Dispatcher, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command
from aiogram.types import BotCommand, InlineQueryResultArticle, InputRichMessage, InputTextMessageContent, Message
from aiohttp import ClientError

from services.common.limits import MAX_UPLOAD

CHECK_TIMEOUT = 180
POLL_INTERVAL = 1
SOURCE_NAMES = {
    "ps": "Photoshop или аналогичный редактор",
    "flux1dev": "Генерация ИИ",
    "flux1filldev": "Правка с помощью ИИ",
    "non-ai": "Без ИИ-изменений",
}
USAGE = "Ответьте на фотографию или файл JPEG, PNG, WebP командой /check или упоминанием бота."
log = logging.getLogger(__name__)
router = Router()


class CheckError(Exception):
    """An error safe to display in the chat."""


class UploadBuffer(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > MAX_UPLOAD:
            raise CheckError("Максимальный размер файла - 20 МиБ.")
        return super().write(data)


async def download_image(message: Message, bot: Bot) -> bytes:
    source = message.reply_to_message
    if source is None:
        raise CheckError(USAGE)
    image = source.photo[-1] if source.photo else source.document
    if image is None:
        raise CheckError(USAGE)
    if image.file_size is not None and image.file_size > MAX_UPLOAD:
        raise CheckError("Максимальный размер файла - 20 МиБ.")
    file = await bot.get_file(image.file_id)
    if file.file_size is not None and file.file_size > MAX_UPLOAD:
        raise CheckError("Максимальный размер файла - 20 МиБ.")
    if not file.file_path:
        raise CheckError("Не удалось получить изображение из Telegram. Повторите проверку.")
    with UploadBuffer() as buffer:
        await bot.download_file(file.file_path, buffer, timeout=30)
        data = buffer.getvalue()
    if not data:
        raise CheckError("Изображение пустое. Отправьте файл повторно.")
    return data


def api_payload(response: httpx.Response) -> dict:
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Expected an API object")
    if not response.is_success:
        detail = payload.get("detail")
        raise CheckError(detail[:1000] if isinstance(detail, str) else "Сервис проверки недоступен. Попробуйте позже.")
    return payload


async def analyze(api: httpx.AsyncClient, data: bytes, caller: str) -> dict:
    async with asyncio.timeout(CHECK_TIMEOUT):
        submission = api_payload(await api.post(
            "/api/analyze", files={"file": ("image", data, "application/octet-stream")},
            headers={"X-Telegram-User": caller}))
        job_id = submission.get("job_id")
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Invalid job ID")
        while True:
            job = api_payload(await api.get(f"/api/jobs/{job_id}"))
            if job.get("status") == "done":
                return job["result"]
            if job.get("status") == "error":
                error = job.get("error")
                raise CheckError(error[:1000] if isinstance(error, str) else "Не удалось выполнить проверку.")
            if job.get("status") not in {"pending", "running"}:
                raise ValueError("Invalid job status")
            await asyncio.sleep(POLL_INTERVAL)


def format_result(result: dict) -> str:
    area = result["area_fraction"]
    if (type(result["manipulated"]) is not bool or type(area) not in {int, float}
            or not math.isfinite(area) or not 0 <= area <= 1):
        raise ValueError("Invalid analysis result")
    manipulated = area >= 0.01
    verdict = "ИИ-генерация" if manipulated else "Настоящее изображение"
    percent = "< 0.1" if 0 < area < 0.001 else f"{area * 100:.1f}"
    if not manipulated and percent == "1.0":
        percent = "< 1"
    lines = [f"# {verdict}", f"**Область возможных изменений:** {percent} %"]
    source = result.get("edit_source") or {}
    label = source.get("label")
    probabilities = source.get("probabilities")
    if probabilities and not source.get("empty_view"):
        values = [probabilities[name] for name in SOURCE_NAMES]
        if (any(type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1
                for value in values) or not math.isclose(sum(values), 1, abs_tol=0.00001)):
            raise ValueError("Invalid class probabilities")
    if not manipulated:
        lines.append("Область возможных изменений меньше 1 %. Изображение считается настоящим.")
        return "\n\n".join(lines)
    if source.get("empty_view") or label not in SOURCE_NAMES:
        lines.append("Тип обработки определить не удалось. Оценки типов обработки недоступны.")
        return "\n\n".join(lines)
    if label == "non-ai":
        lines.append("**Нет уверенности в источнике генерации.** "
                     "Наибольшую оценку модели получил класс без ИИ-изменений.")
    else:
        lines.append(f"**Вероятный тип обработки:** {SOURCE_NAMES[label]}.")
    if probabilities:
        rows = ["| Тип обработки | Оценка модели |", "| :--- | ---: |"]
        for name in sorted(SOURCE_NAMES, key=probabilities.__getitem__, reverse=True):
            title, score = SOURCE_NAMES[name], f"{probabilities[name] * 100:.1f} %"
            if name == label:
                title, score = f"**{title}**", f"**{score}**"
            rows.append(f"| {title} | {score} |")
        lines.extend(["## Типы обработки", "\n".join(rows),
                      "<footer>Проценты в таблице - оценки модели по типам обработки, "
                      "а не доля измененных пикселей.</footer>"])
    else:
        lines.append("Оценки типов обработки недоступны.")
    return "\n\n".join(lines)


async def send_reply(message: Message, bot: Bot, text: str) -> dict:
    if message.guest_query_id:
        sent = await bot.answer_guest_query(
            guest_query_id=message.guest_query_id,
            result=InlineQueryResultArticle(
                id="check", title="Проверка на слоп",
                input_message_content=InputTextMessageContent(message_text=text)),
        )
        return {"inline_message_id": sent.inline_message_id}
    sent = await message.reply(text)
    return {"chat_id": sent.chat.id, "message_id": sent.message_id}


@router.guest_message()
@router.message(Command("check"))
async def check(message: Message, bot: Bot, api: httpx.AsyncClient):
    if message.sender_chat:
        # Telegram hides the user behind anonymous posts; share their sender chat's limit.
        caller = f"chat:{message.sender_chat.id}"
    elif message.from_user:
        caller = f"user:{message.from_user.id}"
    else:
        caller = f"chat:{message.chat.id}"
    target = await send_reply(message, bot, "Проверяю изображение...")
    text = None
    report = None
    try:
        data = await download_image(message, bot)
        report = InputRichMessage(markdown=format_result(await analyze(api, data, caller)))
    except CheckError as error:
        text = str(error)
    except (TimeoutError, httpx.TimeoutException):
        text = "Проверка заняла слишком много времени. Попробуйте еще раз."
    except httpx.RequestError:
        text = "Сервис проверки недоступен. Попробуйте позже."
    except (TelegramAPIError, ClientError):
        text = "Не удалось скачать изображение из Telegram. Проверьте размер файла и повторите попытку."
    except (KeyError, TypeError, ValueError, AttributeError):
        text = "Сервис проверки вернул некорректный результат. Попробуйте позже."
    try:
        await bot.edit_message_text(text=text, rich_message=report, **target)
    except TelegramAPIError as error:
        # Telegram exceptions may include token-bearing download URLs; never log their text.
        log.warning("Cannot update check response: %s", type(error).__name__)


async def main():
    token = os.environ.get("BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Задайте BOT_TOKEN в .env перед запуском Telegram-бота.")
    async with Bot(token=token) as bot, httpx.AsyncClient(
        base_url=os.environ.get("API_URL", "http://127.0.0.1:8000"),
        timeout=httpx.Timeout(30, connect=3), trust_env=False,
    ) as api:
        me = await bot.get_me()
        if not me.supports_guest_queries:
            log.warning("Enable Guest Mode in BotFather to check images outside bot chats.")
        await bot.set_my_commands([BotCommand(command="check", description="Проверить картинку из reply на слоп")])
        dispatcher = Dispatcher()
        dispatcher.include_router(router)
        await dispatcher.start_polling(
            bot, api=api, allowed_updates=["message", "guest_message"],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
