import asyncio

import aiohttp
import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import File, Message, SentGuestMessage, Update, User

from services.bot import app as bot_app


PHOTO = {"photo": [
    {"file_id": "small", "file_unique_id": "small", "width": 80, "height": 60},
    {"file_id": "large", "file_unique_id": "large", "width": 800, "height": 600},
]}
RESULT = {
    "manipulated": True,
    "area_fraction": 0.125,
    "edit_source": {"label": "flux1filldev", "probabilities": {
        "ps": 0.1, "flux1dev": 0.2, "flux1filldev": 0.6, "non-ai": 0.1}},
}
JOB_ID = "a" * 32


class TelegramSession(BaseSession):
    def __init__(self, *, file_size=None, chunks=(b"image-bytes",), stream_error=None,
                 file_error=False, edit_error=False):
        super().__init__()
        self.calls = []
        self.downloads = []
        self.file_size = file_size
        self.chunks = chunks
        self.stream_error = stream_error
        self.file_error = file_error
        self.edit_error = edit_error

    async def close(self):
        pass

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if method.__api_method__ == "getMe":
            return User(id=123, is_bot=True, first_name="NonSlop", username="NonSlopBot")
        if method.__api_method__ == "getFile":
            if self.file_error:
                raise TelegramBadRequest(method, "File is too big")
            return File(file_id=method.file_id, file_unique_id=method.file_id,
                        file_path=f"photos/{method.file_id}.jpg", file_size=self.file_size)
        if method.__api_method__ == "answerGuestQuery":
            return SentGuestMessage(inline_message_id="guest-result")
        if method.__api_method__ == "sendMessage":
            return Message(message_id=77, date=0, chat={"id": method.chat_id, "type": "supergroup"})
        if method.__api_method__ == "editMessageText":
            if self.edit_error:
                raise TelegramBadRequest(method, "Cannot edit private download URL")
            return True
        raise AssertionError(f"Unexpected Telegram method: {method.__api_method__}")

    async def stream_content(self, url, **kwargs):
        self.downloads.append(url)
        if self.stream_error:
            raise self.stream_error
        for chunk in self.chunks:
            yield chunk


def make_update(*, guest=False, text="/check", source=PHOTO, user_id=456,
                sender_chat=None, chat_id=-10001):
    message = {"message_id": 12, "date": 0, "chat": {"id": chat_id, "type": "supergroup"},
               "text": text}
    if user_id is not None:
        message["from"] = {"id": user_id, "is_bot": False, "first_name": "User"}
    if sender_chat is not None:
        message["sender_chat"] = {"id": sender_chat, "type": "channel", "title": "Channel"}
    if text.startswith("/"):
        message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    if source is not None:
        message["reply_to_message"] = {"message_id": 11, "date": 0, "chat": message["chat"], **source}
    if guest:
        message["guest_query_id"] = "guest-query"
    return Update.model_validate({"update_id": 1, "guest_message" if guest else "message": message})


@pytest.fixture(scope="module")
def dispatcher():
    dispatcher = Dispatcher()
    dispatcher.include_router(bot_app.router)
    return dispatcher


@pytest.fixture
def dispatch(dispatcher, monkeypatch):
    monkeypatch.setattr(bot_app, "POLL_INTERVAL", 0)

    def run(update, *, session=None, respond=None):
        session = session or TelegramSession()
        requests = []

        def transport(request):
            requests.append(request)
            if respond is not None:
                return respond(request)
            if request.method == "POST":
                return httpx.Response(202, json={"job_id": JOB_ID})
            return httpx.Response(200, json={"status": "done", "result": RESULT})

        async def check():
            async with Bot(token="123:offline-test-token", session=session) as bot, httpx.AsyncClient(
                base_url="http://api:8000", transport=httpx.MockTransport(transport),
            ) as api:
                await dispatcher.feed_update(bot, update, api=api)

        asyncio.run(check())
        return session, requests

    return run


def methods(session, name):
    return [method for method in session.calls if method.__api_method__ == name]


@pytest.mark.parametrize("guest,text,chat_id", [(True, "@NonSlopBot проверь", -10001),
                                               (False, "/check", -20002),
                                               (False, "/check@NonSlopBot", -30003)])
def test_reply_photo_is_analyzed_and_response_edited(dispatch, guest, text, chat_id):
    session, requests = dispatch(make_update(guest=guest, text=text, chat_id=chat_id))

    assert [method.file_id for method in methods(session, "getFile")] == ["large"]
    assert len(session.downloads) == 1
    assert [(request.method, request.url.path) for request in requests] == [
        ("POST", "/api/analyze"), ("GET", f"/api/jobs/{JOB_ID}")]
    assert b'image-bytes' in requests[0].content
    assert "multipart/form-data" in requests[0].headers["content-type"]
    assert requests[0].headers["X-Telegram-User"] == "user:456"
    edits = methods(session, "editMessageText")
    assert len(edits) == 1
    assert edits[0].text is None
    assert edits[0].rich_message.markdown == bot_app.format_result(RESULT)
    if guest:
        answers = methods(session, "answerGuestQuery")
        assert len(answers) == 1 and answers[0].guest_query_id == "guest-query"
        assert answers[0].result.input_message_content.message_text == "Проверяю изображение..."
        assert not methods(session, "sendMessage")
        assert edits[0].inline_message_id == "guest-result"
        assert edits[0].chat_id is None and edits[0].message_id is None
    else:
        sent = methods(session, "sendMessage")
        assert len(sent) == 1 and sent[0].chat_id == chat_id
        assert sent[0].text == "Проверяю изображение..."
        assert sent[0].reply_parameters.message_id == 12
        assert not methods(session, "answerGuestQuery")
        assert edits[0].chat_id == chat_id and edits[0].message_id == 77
        assert edits[0].inline_message_id is None


@pytest.mark.parametrize("text", ["/check@OtherBot", "/start", "check", "@NonSlopBot проверь"])
def test_unrelated_messages_are_ignored(dispatch, text):
    session, requests = dispatch(make_update(text=text))
    assert not requests and not session.downloads
    assert not [method for method in session.calls if method.__api_method__ != "getMe"]


def test_document_is_forwarded_without_trusting_its_extension(dispatch):
    source = {"document": {"file_id": "document", "file_unique_id": "doc",
                           "file_name": "image.bin", "mime_type": "application/octet-stream"}}
    session, requests = dispatch(make_update(source=source))
    assert [method.file_id for method in methods(session, "getFile")] == ["document"]
    assert b"image-bytes" in requests[0].content
    assert "ИИ-генерация" in methods(session, "editMessageText")[0].rich_message.markdown


@pytest.mark.parametrize("guest,source", [(False, None), (True, {"text": "No image"})])
def test_missing_or_unsupported_reply_returns_usage(dispatch, guest, source):
    session, requests = dispatch(make_update(guest=guest, source=source))
    assert not requests and not session.downloads
    assert methods(session, "editMessageText")[0].text == bot_app.USAGE
    assert methods(session, "editMessageText")[0].rich_message is None
    assert len(methods(session, "answerGuestQuery")) == int(guest)


@pytest.mark.parametrize("stage", ["message", "get_file", "stream"])
def test_upload_limit_checks_metadata_and_actual_stream(dispatch, monkeypatch, stage):
    monkeypatch.setattr(bot_app, "MAX_UPLOAD", 5)
    source = PHOTO
    if stage == "message":
        source = {"document": {"file_id": "large", "file_unique_id": "large", "file_size": 6}}
    session = TelegramSession(file_size=6 if stage == "get_file" else None,
                              chunks=(b"123", b"456") if stage == "stream" else (b"123",))
    session, requests = dispatch(make_update(source=source), session=session)
    assert not requests
    assert "20 МиБ" in methods(session, "editMessageText")[0].text
    assert methods(session, "editMessageText")[0].rich_message is None
    assert len(session.downloads) == int(stage == "stream")
    assert len(methods(session, "getFile")) == int(stage != "message")


def test_empty_download_is_rejected(dispatch):
    session, requests = dispatch(make_update(), session=TelegramSession(chunks=()))
    assert not requests
    assert "Изображение пустое" in methods(session, "editMessageText")[0].text
    assert methods(session, "editMessageText")[0].rich_message is None


def test_pending_and_running_jobs_are_polled_until_done(dispatch):
    states = iter(["pending", "running", "done"])

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json={"status": next(states), "result": RESULT})

    session, requests = dispatch(make_update(), respond=respond)
    assert [request.method for request in requests] == ["POST", "GET", "GET", "GET"]
    assert "ИИ-генерация" in methods(session, "editMessageText")[0].rich_message.markdown


@pytest.mark.parametrize("guest,user_id,sender_chat,caller", [
    (True, 456, -77, "chat:-77"),
    (False, None, None, "chat:-10001"),
])
def test_sender_chat_takes_priority_and_missing_sender_falls_back_to_chat(
        dispatch, guest, user_id, sender_chat, caller):
    _, requests = dispatch(make_update(guest=guest, user_id=user_id, sender_chat=sender_chat))
    assert requests[0].headers["X-Telegram-User"] == caller


@pytest.mark.parametrize("mode,expected", [
    ("busy", "Очередь заполнена"),
    ("duplicate", "Ваше изображение уже в очереди или обрабатывается"),
    ("rejected", "Формат не поддерживается"),
    ("bad_result", "некорректный результат"),
    ("bad_job_id", "некорректный результат"),
    ("bad_json", "некорректный результат"),
    ("bad_status", "некорректный результат"),
    ("timeout", "слишком много времени"),
    ("offline", "Сервис проверки недоступен"),
])
def test_backend_failures_replace_progress_with_error(dispatch, mode, expected):
    def respond(request):
        if mode == "timeout":
            raise httpx.ReadTimeout("private backend address", request=request)
        if mode == "offline":
            raise httpx.ConnectError("private backend address", request=request)
        if mode == "busy":
            return httpx.Response(429, json={"detail": "Очередь заполнена"})
        if mode == "duplicate":
            return httpx.Response(429, json={"detail": "Ваше изображение уже в очереди или обрабатывается"})
        if mode == "bad_json":
            return httpx.Response(200, text="invalid json")
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "../private" if mode == "bad_job_id" else JOB_ID})
        if mode == "rejected":
            return httpx.Response(200, json={"status": "error", "error": "Формат не поддерживается"})
        if mode == "bad_status":
            return httpx.Response(200, json={"status": "surprise"})
        return httpx.Response(200, json={"status": "done", "result": {"manipulated": "yes"}})

    session, requests = dispatch(make_update(), respond=respond)
    edits = methods(session, "editMessageText")
    assert len(edits) == 1 and expected in edits[0].text
    assert edits[0].rich_message is None
    assert "private" not in edits[0].text
    if mode == "bad_job_id":
        assert len(requests) == 1
    if mode == "duplicate":
        assert len(requests) == 1 and requests[0].headers["X-Telegram-User"] == "user:456"


def test_total_timeout_bounds_a_job_that_never_finishes(dispatch, monkeypatch):
    monkeypatch.setattr(bot_app, "CHECK_TIMEOUT", 0.01)
    monkeypatch.setattr(bot_app, "POLL_INTERVAL", 1)

    def respond(request):
        return httpx.Response(202, json={"job_id": JOB_ID, "status": "pending"})

    session, _ = dispatch(make_update(guest=True), respond=respond)
    assert "слишком много времени" in methods(session, "editMessageText")[0].text
    assert methods(session, "editMessageText")[0].rich_message is None
    assert len(methods(session, "answerGuestQuery")) == 1


@pytest.mark.parametrize("session", [TelegramSession(file_error=True),
                                     TelegramSession(stream_error=aiohttp.ClientError("private file URL"))])
def test_telegram_download_errors_are_safe(dispatch, session, caplog):
    session, requests = dispatch(make_update(), session=session)
    assert not requests
    assert "Не удалось скачать изображение" in methods(session, "editMessageText")[0].text
    assert methods(session, "editMessageText")[0].rich_message is None
    assert "private file URL" not in caplog.text


def test_failed_result_edit_does_not_log_exception_text(dispatch, caplog):
    dispatch(make_update(guest=True), session=TelegramSession(edit_error=True))
    assert "TelegramBadRequest" in caplog.text
    assert "private download URL" not in caplog.text


def test_result_formatting_uses_rich_table_with_sorted_and_highlighted_scores():
    text = bot_app.format_result(RESULT)

    assert text.startswith("# ИИ-генерация")
    assert "NonSlop" not in text
    assert "**Область возможных изменений:** 12.5 %" in text
    assert "**Вероятный тип обработки:** Правка с помощью ИИ." in text
    assert "## Типы обработки" in text
    table = [line for line in text.splitlines() if line.startswith("|")]
    assert table[0] == "| Тип обработки | Оценка модели |"
    assert table[2:] == [
        "| **Правка с помощью ИИ** | **60.0 %** |",
        "| Генерация ИИ | 20.0 % |",
        "| Photoshop или аналогичный редактор | 10.0 % |",
        "| Без ИИ-изменений | 10.0 % |",
    ]
    assert ("<footer>Проценты в таблице - оценки модели по типам обработки, "
            "а не доля измененных пикселей.</footer>") in text


def test_non_ai_attribution_reports_uncertain_source_without_hiding_ai_verdict_or_scores():
    text = bot_app.format_result({**RESULT, "attribution_status": "disagrees", "edit_source": {
        "label": "non-ai", "probabilities": {
            "ps": 0.1, "flux1dev": 0.2, "flux1filldev": 0.1, "non-ai": 0.6}}})

    assert text.startswith("# ИИ-генерация")
    assert "Нет уверенности в источнике генерации." in text
    assert "Наибольшую оценку модели получил класс без ИИ-изменений." in text
    assert "Вероятный тип обработки" not in text
    assert "| **Без ИИ-изменений** | **60.0 %** |" in text
    assert "**Правка с помощью ИИ**" not in text
    assert "**Генерация ИИ**" not in text


@pytest.mark.parametrize("source", [
    {"label": "non-ai", "empty_view": True, "probabilities": RESULT["edit_source"]["probabilities"]},
    None,
    {"label": "unknown", "probabilities": RESULT["edit_source"]["probabilities"]},
    {"probabilities": RESULT["edit_source"]["probabilities"]},
])
def test_changes_with_unavailable_attribution_do_not_claim_the_mask_is_empty(source):
    text = bot_app.format_result({**RESULT, "edit_source": source})

    assert text.startswith("# ИИ-генерация")
    assert "Тип обработки определить не удалось. Оценки типов обработки недоступны." in text
    assert "Вероятный тип обработки" not in text
    assert "Маска изменений пуста" not in text
    assert "| Тип обработки |" not in text
    assert "60.0 %" not in text


@pytest.mark.parametrize("probabilities", [None, {}])
def test_known_source_without_scores_explains_why_there_is_no_table(probabilities):
    text = bot_app.format_result({**RESULT, "edit_source": {
        "label": "flux1filldev", "probabilities": probabilities}})

    assert "**Вероятный тип обработки:** Правка с помощью ИИ." in text
    assert "Оценки типов обработки недоступны." in text
    assert "| Тип обработки |" not in text


@pytest.mark.parametrize("area", [0, 0.0001, 0.009, 0.009999])
def test_area_below_one_percent_does_not_show_stale_attribution_or_scores(area):
    text = bot_app.format_result({**RESULT, "area_fraction": area})

    assert text.startswith("# Настоящее изображение")
    assert "Область возможных изменений меньше 1 %. Изображение считается настоящим." in text
    assert "1.0 %" not in text
    assert "Вероятный тип обработки" not in text
    assert "Правка с помощью ИИ" not in text
    assert "| Тип обработки |" not in text


@pytest.mark.parametrize("area,expected", [
    (0, "0.0 %"), (0.0001, "< 0.1 %"), (0.009, "0.9 %"),
    (0.009999, "< 1 %"), (0.01, "1.0 %"), (1, "100.0 %"),
])
def test_result_formatting_preserves_tiny_areas(area, expected):
    text = bot_app.format_result({"manipulated": area > 0, "area_fraction": area})
    assert text.startswith("# ИИ-генерация" if area >= 0.01 else "# Настоящее изображение")
    assert expected in text


@pytest.mark.parametrize("area", [0.01, 0.01000001])
def test_area_at_or_above_one_percent_selects_model_prediction_even_with_old_verdict(area):
    text = bot_app.format_result({**RESULT, "manipulated": False, "area_fraction": area})

    assert text.startswith("# ИИ-генерация")
    assert "**Вероятный тип обработки:** Правка с помощью ИИ." in text
    assert "| **Правка с помощью ИИ** | **60.0 %** |" in text


@pytest.mark.parametrize("label", ["ps", "flux1dev", "flux1filldev"])
def test_ai_source_uses_the_highest_model_prediction(label):
    text = bot_app.format_result({**RESULT, "edit_source": {
        "label": label, "probabilities": {
            name: 0.7 if name == label else 0.1 for name in bot_app.SOURCE_NAMES}}})

    assert f"**Вероятный тип обработки:** {bot_app.SOURCE_NAMES[label]}." in text
    assert f"| **{bot_app.SOURCE_NAMES[label]}** | **70.0 %** |" in text
    assert "Нет уверенности в источнике генерации" not in text


@pytest.mark.parametrize("guest", [False, True])
@pytest.mark.parametrize("area", [0.009999, 0.01, 0.01000001])
def test_threshold_report_is_delivered_for_ordinary_and_guest_replies(dispatch, guest, area):
    result = {**RESULT, "area_fraction": area}

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json={"status": "done", "result": result})

    session, _ = dispatch(make_update(guest=guest), respond=respond)
    report = methods(session, "editMessageText")[0].rich_message.markdown

    assert report == bot_app.format_result(result)
    assert report.startswith("# ИИ-генерация" if area >= 0.01 else "# Настоящее изображение")
    assert ("| Тип обработки |" in report) == (area >= 0.01)


@pytest.mark.parametrize("result", [
    {"manipulated": 1, "area_fraction": 0.1},
    {"manipulated": True, "area_fraction": float("nan")},
    {"manipulated": True, "area_fraction": -0.1},
    {"manipulated": True, "area_fraction": 1.1},
    {"manipulated": True, "area_fraction": 0.1, "edit_source": {"probabilities": {
        "ps": 0.2, "flux1dev": 0.2, "flux1filldev": 0.2, "non-ai": 0.2}}},
])
def test_invalid_result_values_are_rejected(result):
    with pytest.raises(ValueError):
        bot_app.format_result(result)
