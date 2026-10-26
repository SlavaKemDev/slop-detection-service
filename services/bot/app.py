"""Telegram entry point; all image analysis stays in the existing API service."""

import asyncio
import base64
import io
import logging
import math
import os
import re
from contextlib import asynccontextmanager

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramRetryAfter
from aiogram.filters import Command
from aiogram.types import (
    BotCommand, BufferedInputFile, InlineQueryResultArticle, InputMediaPhoto,
    InputRichMessage, InputRichMessageMedia, InputTextMessageContent, Message,
)
from aiohttp import ClientError, web

from services.common.limits import MAX_UPLOAD

CHECK_TIMEOUT = 180
POLL_INTERVAL = 1
PROGRESS_INTERVAL = 3
SOURCE_NAMES = {
    "ps": "Photoshop или аналогичный редактор",
    "flux1dev": "Генерация ИИ",
    "flux1filldev": "Правка с помощью ИИ",
    "non-ai": "Без ИИ-изменений",
}
PRIVATE_USAGE = "В ЛС просто пришлите фото или файл JPEG, PNG, WebP без команды."
CHAT_USAGE = "В чатах ответьте на фото или файл командой /check@{username}."
MENTION_USAGE = ("В любом чате можно отправить фото с @{username} в начале подписи "
                 "или ответить на фото сообщением, начинающимся с @{username}.")
USAGE = f"{PRIVATE_USAGE}\n\n{CHAT_USAGE}\n\n{MENTION_USAGE}"
log = logging.getLogger(__name__)
router = Router()


class CheckError(Exception):
    """An error safe to display in the chat."""


class UploadBuffer(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > MAX_UPLOAD:
            raise CheckError("Максимальный размер файла - 20 МиБ.")
        return super().write(data)


async def download_image(message: Message, bot: Bot) -> tuple[bytes, bool]:
    source = message if message.photo or message.document else message.reply_to_message
    if source is None or not (source.photo or source.document):
        raise CheckError(USAGE.format(username=(await bot.me()).username))
    image = source.photo[-1] if source.photo else source.document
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
    return data, bool(source.has_media_spoiler)


def api_payload(response: httpx.Response) -> dict:
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Expected an API object")
    if not response.is_success:
        detail = payload.get("detail")
        raise CheckError(detail[:1000] if isinstance(detail, str) else "Сервис проверки недоступен. Попробуйте позже.")
    return payload


async def analyze(api: httpx.AsyncClient, data: bytes, caller: str, bot: Bot, target: dict) -> dict:
    async with asyncio.timeout(CHECK_TIMEOUT):
        submission = api_payload(await api.post(
            "/api/analyze", files={"file": ("image", data, "application/octet-stream")},
            headers={"X-Telegram-User": caller}))
        job_id = submission.get("job_id")
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Invalid job ID")
        loop = asyncio.get_running_loop()
        last_progress = "Проверяю изображение..."
        next_progress_at = 0
        while True:
            job = api_payload(await api.get(f"/api/jobs/{job_id}"))
            status = job.get("status")
            if status == "done":
                return job["result"]
            if status == "error":
                error = job.get("error")
                raise CheckError(error[:1000] if isinstance(error, str) else "Не удалось выполнить проверку.")
            if status not in {"pending", "running"}:
                raise ValueError("Invalid job status")
            progress = "Проверяю изображение..."
            if status == "pending":
                position = job.get("queue_ahead")
                if type(position) is int and position >= 0:
                    progress = f"В очереди. Перед вами запросов: {position}."
                else:
                    position = job.get("queue_position")
                    progress = (f"Позиция в очереди: {position}." if type(position) is int and position > 0
                                else "В очереди...")
            if progress != last_progress and loop.time() >= next_progress_at:
                delay = PROGRESS_INTERVAL
                try:
                    await bot.edit_message_text(text=progress, request_timeout=3, **target)
                except TelegramRetryAfter as error:
                    delay = max(delay, error.retry_after)
                except (TelegramAPIError, ClientError, TimeoutError) as error:
                    log.warning("Cannot update check progress: %s", type(error).__name__)
                else:
                    last_progress = progress
                next_progress_at = loop.time() + delay
            await asyncio.sleep(POLL_INTERVAL)


def format_result(result: dict) -> str:
    area = result["area_fraction"]
    if (type(result["manipulated"]) is not bool or type(area) not in {int, float}
            or not math.isfinite(area) or not 0 <= area <= 1):
        raise ValueError("Invalid analysis result")
    manipulated = area >= 0.01
    verdict = "Вероятная ИИ-генерация" if manipulated else "Вероятно, настоящее изображение"
    percent = "< 0.1" if 0 < area < 0.001 else f"{area * 100:.1f}"
    if not manipulated and percent == "1.0":
        percent = "< 1"
    lines = [f"# {verdict}", f"**Область возможных изменений:** {percent} %"]
    source = result.get("edit_source") or {}
    explanation = result.get("explanation")
    if isinstance(explanation, dict) and explanation.get("version") == 1:
        lines.append("## Что обнаружено\n\n" + explanation["summary"])
        details = explanation.get("regions", [])
        if details:
            lines.append("\n".join("- " + item["text"] for item in details[:3]))
        if explanation.get("total_count", 0) > 3:
            lines.append("В сообщении описаны только три крупнейшие области, остальные выделения не перечислены.")
    label = source.get("label")
    probabilities = source.get("probabilities")
    if probabilities and not source.get("empty_view"):
        values = [probabilities[name] for name in SOURCE_NAMES]
        if (any(type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1
                for value in values) or not math.isclose(sum(values), 1, abs_tol=0.00001)):
            raise ValueError("Invalid class probabilities")
    if not manipulated:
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
        lines.extend(["<details><summary>Оценки вариантов</summary>", "\n".join(rows), "</details>"])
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


@router.message(Command("start"))
async def start(message: Message, bot: Bot):
    username = (await bot.me()).username
    instructions = PRIVATE_USAGE if message.chat.type == "private" else CHAT_USAGE
    await message.answer((
        "Ищу возможные ИИ-изменения на фотографиях и показываю подозрительные области.\n\n"
        f"{instructions}\n\n{MENTION_USAGE}\n\n"
        "Чтобы сохранить качество, отправляйте изображение как файл.").format(username=username))


async def leading_mention(message: Message, bot: Bot) -> bool:
    text = message.text or message.caption or ""
    if not text.startswith("@"):
        return False
    username = (await bot.me()).username
    return bool(username and text.split(maxsplit=1)[0].casefold() == f"@{username}".casefold())


@router.guest_message(leading_mention)
@router.guest_message(Command("check"))
@router.message(leading_mention)
@router.message(F.chat.type == "private", F.photo | F.document)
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
        data, has_spoiler = await download_image(message, bot)
        result = await analyze(api, data, caller, bot, target)
        markdown = format_result(result)
        media = None
        if not message.guest_query_id:
            preview = base64.b64decode(result["preview_base64"], validate=True)
            if not preview or len(preview) > 10_000_000:
                raise ValueError("Invalid preview size")
            title, details = markdown.split("\n\n", 1)
            # Rich-message uploads ignore InputMediaPhoto.has_spoiler; set it on the image block.
            preview_markup = ('<img src="tg://photo?id=preview" tg-spoiler/>' if has_spoiler
                              else "![Маска изменений и ROI](tg://photo?id=preview)")
            markdown = f"{title}\n\n{preview_markup}\n\n{details}"
            media = [InputRichMessageMedia(
                id="preview", media=InputMediaPhoto(
                    media=BufferedInputFile(preview, filename="preview.png")))]
        report = InputRichMessage(markdown=markdown, media=media)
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
        try:
            await bot.edit_message_text(text=text, rich_message=report, **target)
        except TelegramRetryAfter as error:
            await asyncio.sleep(error.retry_after)
            await bot.edit_message_text(text=text, rich_message=report, **target)
    except (TelegramAPIError, ClientError, TimeoutError) as error:
        # Telegram exceptions may include token-bearing download URLs; never log their text.
        log.warning("Cannot update check response: %s", type(error).__name__)


@asynccontextmanager
async def bot_info(username):
    async def info(request):
        return web.json_response({"username": username})

    app = web.Application()
    app.router.add_get("/info", info)
    runner = web.AppRunner(app, access_log=None)
    try:
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", 8002).start()
        yield
    finally:
        await runner.cleanup()


async def main():
    token = os.environ.get("BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Задайте BOT_TOKEN в .env перед запуском Telegram-бота.")
    async with Bot(token=token) as bot, httpx.AsyncClient(
        base_url=os.environ.get("API_URL", "http://127.0.0.1:8000"),
        timeout=httpx.Timeout(30, connect=3), trust_env=False,
    ) as api:
        me = await bot.me()
        if not me.supports_guest_queries:
            log.warning("Enable Guest Mode in BotFather to check images outside bot chats.")
        await bot.set_my_commands([
            BotCommand(command="start", description="Что умеет бот и как им пользоваться"),
            BotCommand(command="check", description="Проверить изображение"),
        ])
        dispatcher = Dispatcher()
        dispatcher.include_router(router)
        async with bot_info(me.username):
            await dispatcher.start_polling(
                bot, api=api, allowed_updates=["message", "guest_message"],
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
