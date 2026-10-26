import asyncio
import base64
import json
import re

import aiohttp
import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.types import File, Message, SentGuestMessage, Update, User

from services.bot import app as bot_app


PHOTO = {"photo": [
    {"file_id": "small", "file_unique_id": "small", "width": 80, "height": 60},
    {"file_id": "large", "file_unique_id": "large", "width": 800, "height": 600},
]}
DOCUMENT = {"document": {"file_id": "document", "file_unique_id": "doc",
                         "file_name": "image.bin", "mime_type": "application/octet-stream"}}
PREVIEW_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)
PREVIEW_PNG = base64.b64decode(PREVIEW_BASE64)
PREVIEW_MARKDOWN = "![Маска изменений и ROI](tg://photo?id=preview)"
SPOILER_PREVIEW_MARKUP = '<img src="tg://photo?id=preview" tg-spoiler/>'
RESULT = {
    "manipulated": True,
    "area_fraction": 0.125,
    "preview_base64": PREVIEW_BASE64,
    "edit_source": {"label": "flux1filldev", "probabilities": {
        "ps": 0.1, "flux1dev": 0.2, "flux1filldev": 0.6, "non-ai": 0.1}},
}
JOB_ID = "a" * 32


class TelegramSession(BaseSession):
    def __init__(self, *, file_size=None, chunks=(b"image-bytes",), stream_error=None,
                 file_error=False, edit_error=False, username="NonSlopBot", edit_error_once=None):
        super().__init__()
        self.calls = []
        self.downloads = []
        self.file_size = file_size
        self.chunks = chunks
        self.stream_error = stream_error
        self.file_error = file_error
        self.edit_error = edit_error
        self.username = username
        self.edit_error_once = edit_error_once

    async def close(self):
        pass

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if method.__api_method__ == "getMe":
            return User(id=123, is_bot=True, first_name="Non Slop", username=self.username)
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
            if self.edit_error_once:
                error, self.edit_error_once = self.edit_error_once, None
                if error == "retry_after":
                    raise TelegramRetryAfter(method, "private progress URL", retry_after=5)
                if error == "timeout":
                    raise TimeoutError("private progress URL")
                raise (TelegramBadRequest(method, "private progress URL") if error == "telegram"
                       else aiohttp.ClientError("private progress URL"))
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
                sender_chat=None, chat_id=-10001, attachment=None, chat_type="supergroup"):
    message = {"message_id": 12, "date": 0, "chat": {"id": chat_id, "type": chat_type}}
    if text:
        message["caption" if attachment else "text"] = text
    if attachment:
        message.update(attachment)
    if user_id is not None:
        message["from"] = {"id": user_id, "is_bot": False, "first_name": "User"}
    if sender_chat is not None:
        message["sender_chat"] = {"id": sender_chat, "type": "channel", "title": "Channel"}
    if text.startswith("/"):
        message["caption_entities" if attachment else "entities"] = [
            {"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    elif "@" in text:
        message["caption_entities" if attachment else "entities"] = [
            {"type": "mention", "offset": match.start(), "length": len(match.group())}
            for match in re.finditer(r"@[A-Za-z0-9_]+", text)]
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
    monkeypatch.setattr(bot_app, "PROGRESS_INTERVAL", 0)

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
                                               (True, "@nonslopbot\tпроверь", -10002),
                                               (True, "/check", -10003),
                                               (True, "/check@NonSlopBot", -10004),
                                               (False, "/check", -20002),
                                               (False, "/check@NonSlopBot", -30003),
                                               (False, "@NonSlopBot проверь", -60006),
                                               (False, "@nonslopbot\tпроверь", -70007),
                                               (False, "@NonSlopBot", -80008)])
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
    report = edits[0].rich_message
    assert "tg-spoiler" not in report.markdown
    assert report.markdown.replace(f"\n\n{PREVIEW_MARKDOWN}", "", 1) == bot_app.format_result(RESULT)
    if guest:
        assert report.markdown == bot_app.format_result(RESULT)
        assert report.media is None
        answers = methods(session, "answerGuestQuery")
        assert len(answers) == 1 and answers[0].guest_query_id == "guest-query"
        assert answers[0].result.input_message_content.message_text == "Проверяю изображение..."
        assert not methods(session, "sendMessage")
        assert edits[0].inline_message_id == "guest-result"
        assert edits[0].chat_id is None and edits[0].message_id is None
    else:
        assert report.markdown.split("\n\n")[1] == PREVIEW_MARKDOWN
        assert len(report.media) == 1 and report.media[0].id == "preview"
        assert report.media[0].media.type == "photo"
        assert report.media[0].media.media.filename == "preview.png"
        assert report.media[0].media.media.data == PREVIEW_PNG
        sent = methods(session, "sendMessage")
        assert len(sent) == 1 and sent[0].chat_id == chat_id
        assert sent[0].text == "Проверяю изображение..."
        assert sent[0].reply_parameters.message_id == 12
        assert not methods(session, "answerGuestQuery")
        assert edits[0].chat_id == chat_id and edits[0].message_id == 77
        assert edits[0].inline_message_id is None


@pytest.mark.parametrize("spoiler", [False, True])
def test_preview_is_uploaded_as_multipart_media_in_the_same_report(dispatch, spoiler):
    session, _ = dispatch(make_update(source={**PHOTO, "has_media_spoiler": spoiler}))
    edit = methods(session, "editMessageText")[0]
    bot = Bot(token="123:offline-test-token", session=session)
    files = {}

    report = json.loads(session.prepare_value(edit.rich_message, bot=bot, files=files))

    markup = SPOILER_PREVIEW_MARKUP if spoiler else PREVIEW_MARKDOWN
    assert markup in report["markdown"]
    assert (PREVIEW_MARKDOWN in report["markdown"]) is not spoiler
    assert len(report["media"]) == 1 and report["media"][0]["id"] == "preview"
    media = report["media"][0]["media"]
    assert media["type"] == "photo" and media["media"].startswith("attach://")
    assert len(files) == 1
    upload = files[media["media"].removeprefix("attach://")]
    assert upload.filename == "preview.png" and upload.data == PREVIEW_PNG
    assert [call.__api_method__ for call in session.calls if call.__api_method__ != "getMe"] == [
        "sendMessage", "getFile", "editMessageText"]


@pytest.mark.parametrize("attachment,source,text,chat_type,spoiler", [
    (None, {**PHOTO, "has_media_spoiler": True}, "/check", "supergroup", True),
    ({**PHOTO, "has_media_spoiler": True}, None, "/check", "supergroup", True),
    ({**PHOTO, "has_media_spoiler": True}, None, "", "private", True),
    (DOCUMENT, {**PHOTO, "has_media_spoiler": True}, "/check", "supergroup", False),
    ({**PHOTO, "has_media_spoiler": True}, DOCUMENT, "/check", "supergroup", True),
    (PHOTO, {**PHOTO, "has_media_spoiler": True}, "/check", "supergroup", False),
])
def test_rich_preview_preserves_only_the_selected_attachment_spoiler(
        dispatch, attachment, source, text, chat_type, spoiler):
    session, requests = dispatch(make_update(attachment=attachment, source=source, text=text,
                                            chat_type=chat_type,
                                            chat_id=456 if chat_type == "private" else -10001))
    report = methods(session, "editMessageText")[0].rich_message
    markup = SPOILER_PREVIEW_MARKUP if spoiler else PREVIEW_MARKDOWN

    assert [request.method for request in requests] == ["POST", "GET"]
    assert report.markdown.replace(f"\n\n{markup}", "", 1) == bot_app.format_result(RESULT)
    assert (PREVIEW_MARKDOWN in report.markdown) is not spoiler
    assert ("tg-spoiler" in report.markdown) is spoiler
    assert report.media[0].media.media.data == PREVIEW_PNG


def test_guest_spoiler_report_remains_text_only(dispatch):
    session, _ = dispatch(make_update(guest=True, source={**PHOTO, "has_media_spoiler": True}))
    report = methods(session, "editMessageText")[0].rich_message

    assert report.media is None and report.markdown == bot_app.format_result(RESULT)
    assert "tg://photo" not in report.markdown


@pytest.mark.parametrize("case", ["missing", "invalid", "empty", "null", "oversized"])
def test_invalid_preview_replaces_progress_with_safe_error(dispatch, case):
    result = {**RESULT}
    if case == "missing":
        del result["preview_base64"]
    elif case == "oversized":
        result["preview_base64"] = base64.b64encode(b"x" * 10_000_001).decode()
    else:
        result["preview_base64"] = {"invalid": "private file URL", "empty": "", "null": None}[case]

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json={"status": "done", "result": result})

    session, _ = dispatch(make_update(), respond=respond)
    edits = methods(session, "editMessageText")

    assert len(edits) == 1 and "некорректный результат" in edits[0].text
    assert edits[0].rich_message is None
    assert "private" not in edits[0].text


def test_guest_report_does_not_require_a_preview(dispatch):
    result = {key: value for key, value in RESULT.items() if key != "preview_base64"}

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json={"status": "done", "result": result})

    session, _ = dispatch(make_update(guest=True), respond=respond)
    edits = methods(session, "editMessageText")

    assert len(edits) == 1 and edits[0].text is None
    assert edits[0].rich_message.markdown == bot_app.format_result(result)
    assert edits[0].rich_message.media is None
    assert not methods(session, "sendMessage")


@pytest.mark.parametrize("attachment", [None, PHOTO])
def test_guest_reply_to_previous_report_without_explicit_call_is_ignored(dispatch, attachment):
    previous_report = {
        "from": {"id": 123, "is_bot": True, "first_name": "Non Slop", "username": "NonSlopBot"},
        "text": "Вероятно, настоящее изображение",
    }

    session, requests = dispatch(make_update(guest=True, text="всё так", source=previous_report,
                                            attachment=attachment))

    assert not requests and not session.downloads
    assert not [method for method in session.calls if method.__api_method__ != "getMe"]


@pytest.mark.parametrize("text", [
    "/check@OtherBot", "/verify", "/verify@NonSlopBot", "/verify@OtherBot", "/start@OtherBot", "check",
    "Проверь @NonSlopBot", "@OtherBot проверь", "@NonSlopBotFake проверь", "@NonSlopBot, проверь",
])
@pytest.mark.parametrize("guest", [False, True])
def test_unrelated_messages_are_ignored(dispatch, text, guest):
    session, requests = dispatch(make_update(text=text, guest=guest))
    assert not requests and not session.downloads
    assert not [method for method in session.calls if method.__api_method__ != "getMe"]


@pytest.mark.parametrize("chat_type,attachment,file_id", [
    ("private", PHOTO, "large"),
    ("private", DOCUMENT, "document"),
    ("group", PHOTO, None),
    ("supergroup", DOCUMENT, None),
])
def test_bare_main_attachment_is_analyzed_only_in_private_chats(dispatch, chat_type, attachment, file_id):
    update = make_update(text="", source=None, attachment=attachment, chat_type=chat_type,
                         chat_id=456 if chat_type == "private" else -10001)
    assert update.message.text is None and update.message.caption is None

    session, requests = dispatch(update)

    if file_id:
        assert [method.file_id for method in methods(session, "getFile")] == [file_id]
        assert [request.method for request in requests] == ["POST", "GET"]
        assert methods(session, "editMessageText")[0].rich_message.media[0].media.media.data == PREVIEW_PNG
    else:
        assert not requests and not session.downloads
        assert not [method for method in session.calls if method.__api_method__ != "getMe"]


def test_private_text_reply_does_not_automatically_analyze_reply_media(dispatch):
    session, requests = dispatch(make_update(text="Привет", chat_type="private", chat_id=456))

    assert not requests and not session.downloads
    assert not [method for method in session.calls if method.__api_method__ != "getMe"]


def test_private_attachment_is_analyzed_even_with_foreign_command_caption(dispatch):
    session, requests = dispatch(make_update(text="/check@OtherBot", source=None, attachment=PHOTO,
                                            chat_type="private", chat_id=456))

    assert [method.file_id for method in methods(session, "getFile")] == ["large"]
    assert [request.method for request in requests] == ["POST", "GET"]


@pytest.mark.parametrize("text,attachment,source,chat_type,file_id", [
    ("@NonSlopBot проверь", PHOTO, None, "supergroup", "large"),
    ("@NonSlopBot", DOCUMENT, None, "group", "document"),
    ("@nonslopbot\nпроверь", None, DOCUMENT, "private", "document"),
    ("/check@NonSlopBot", PHOTO, None, "group", "large"),
])
def test_check_or_leading_mention_accepts_caption_and_reply_in_any_chat(
        dispatch, text, attachment, source, chat_type, file_id):
    session, requests = dispatch(make_update(text=text, attachment=attachment, source=source,
                                            chat_type=chat_type,
                                            chat_id=456 if chat_type == "private" else -10001))

    assert [method.file_id for method in methods(session, "getFile")] == [file_id]
    assert [request.method for request in requests] == ["POST", "GET"]
    assert methods(session, "editMessageText")[0].rich_message.media[0].media.media.data == PREVIEW_PNG


def test_leading_mention_uses_current_bot_username(dispatch):
    session, requests = dispatch(make_update(text="@renamedcheckerbot проверь"),
                                 session=TelegramSession(username="RenamedCheckerBot"))

    assert [method.file_id for method in methods(session, "getFile")] == ["large"]
    assert [request.method for request in requests] == ["POST", "GET"]

    old_name, requests = dispatch(make_update(text="@NonSlopBot проверь"),
                                  session=TelegramSession(username="RenamedCheckerBot"))
    assert not requests and not old_name.downloads
    assert not [method for method in old_name.calls if method.__api_method__ != "getMe"]


@pytest.mark.parametrize("guest", [False, True])
@pytest.mark.parametrize("text,attachment,source", [
    ("@nonslopai проверь", None, PHOTO),
    ("@NonSlopAI проверь", PHOTO, None),
    ("/check@NonSlopAI", None, PHOTO),
])
def test_current_username_accepts_mentions_and_commands_in_captions_and_replies(
        dispatch, guest, text, attachment, source):
    session, requests = dispatch(make_update(guest=guest, text=text, attachment=attachment, source=source),
                                 session=TelegramSession(username="NonSlopAI"))

    assert [method.file_id for method in methods(session, "getFile")] == ["large"]
    assert [request.method for request in requests] == ["POST", "GET"]
    assert len(methods(session, "getMe")) == 1


@pytest.mark.parametrize("guest", [False, True])
@pytest.mark.parametrize("text", ["@NonSlopBot проверь", "/check@NonSlopBot"])
def test_previous_username_is_ignored_after_rename(dispatch, guest, text):
    session, requests = dispatch(make_update(guest=guest, text=text),
                                 session=TelegramSession(username="NonSlopAI"))

    assert not requests and not session.downloads
    assert not [method for method in session.calls if method.__api_method__ != "getMe"]


@pytest.mark.parametrize("username", ["NonSlopBot", "NonSlopAI"])
@pytest.mark.parametrize("chat_type,attachment", [
    ("private", None), ("private", PHOTO), ("supergroup", None),
])
def test_start_explains_chat_specific_and_mention_usage_without_analyzing(
        dispatch, chat_type, attachment, username):
    session, requests = dispatch(make_update(text="/start", chat_type=chat_type, attachment=attachment,
                                            chat_id=456 if chat_type == "private" else -10001),
                                 session=TelegramSession(username=username))

    assert not requests and not session.downloads and not methods(session, "editMessageText")
    replies = methods(session, "sendMessage")
    assert len(replies) == 1
    text = replies[0].text
    assert f"@{username}" in text and "подпис" in text and "ответ" in text and "любом чате" in text
    assert len(methods(session, "getMe")) == 1
    if username != "NonSlopBot":
        assert "@NonSlopBot" not in text
    assert "ИИ" in text
    if chat_type == "private":
        assert "фото" in text.lower() and "без команды" in text and "/check" not in text
    else:
        assert f"/check@{username}" in text and "без команды" not in text


def test_document_is_forwarded_without_trusting_its_extension(dispatch):
    session, requests = dispatch(make_update(source=DOCUMENT))
    assert [method.file_id for method in methods(session, "getFile")] == ["document"]
    assert b"image-bytes" in requests[0].content
    assert "Вероятная ИИ-генерация" in methods(session, "editMessageText")[0].rich_message.markdown


@pytest.mark.parametrize("guest,attachment,source,file_id", [
    (False, PHOTO, None, "large"),
    (True, DOCUMENT, None, "document"),
    (True, PHOTO, DOCUMENT, "large"),
    (False, DOCUMENT, PHOTO, "document"),
])
def test_check_caption_uses_main_attachment_before_reply(dispatch, guest, attachment, source, file_id):
    update = make_update(guest=guest, attachment=attachment, source=source)
    message = update.guest_message if guest else update.message
    assert message.text is None and message.entities is None
    assert message.caption == "/check" and message.caption_entities[0].type == "bot_command"

    session, requests = dispatch(update)

    assert [method.file_id for method in methods(session, "getFile")] == [file_id]
    assert len(session.downloads) == 1
    assert [request.method for request in requests] == ["POST", "GET"]
    assert b"image-bytes" in requests[0].content
    report = methods(session, "editMessageText")[0].rich_message.markdown
    assert report.replace(f"\n\n{PREVIEW_MARKDOWN}", "", 1) == bot_app.format_result(RESULT)
    assert len(methods(session, "answerGuestQuery")) == int(guest)
    assert len(methods(session, "sendMessage")) == int(not guest)


@pytest.mark.parametrize("text", ["@nonslopbot проверь", "/check@NonSlopBot"])
def test_explicit_guest_caption_still_analyzes_main_photo(dispatch, text):
    session, requests = dispatch(make_update(guest=True, text=text, attachment=PHOTO, source=None))

    assert [method.file_id for method in methods(session, "getFile")] == ["large"]
    assert [request.method for request in requests] == ["POST", "GET"]
    assert len(methods(session, "answerGuestQuery")) == 1
    report = methods(session, "editMessageText")[0].rich_message
    assert report.markdown == bot_app.format_result(RESULT) and report.media is None


def test_oversized_main_attachment_does_not_fall_back_to_reply(dispatch, monkeypatch):
    monkeypatch.setattr(bot_app, "MAX_UPLOAD", 5)
    attachment = {"document": {**DOCUMENT["document"], "file_size": 6}}

    session, requests = dispatch(make_update(attachment=attachment, source=PHOTO))

    assert not requests and not session.downloads and not methods(session, "getFile")
    assert "20 МиБ" in methods(session, "editMessageText")[0].text
    assert methods(session, "editMessageText")[0].rich_message is None


@pytest.mark.parametrize("username", ["NonSlopBot", "NonSlopAI"])
@pytest.mark.parametrize("guest,source", [(False, None), (True, {"text": "No image"})])
def test_missing_or_unsupported_reply_returns_usage(dispatch, guest, source, username):
    session, requests = dispatch(make_update(guest=guest, source=source),
                                 session=TelegramSession(username=username))
    assert not requests and not session.downloads
    text = methods(session, "editMessageText")[0].text
    assert text == bot_app.USAGE.format(username=username)
    assert f"/check@{username}" in text
    if username != "NonSlopBot":
        assert "@NonSlopBot" not in text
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


@pytest.mark.parametrize("guest", [False, True])
def test_queue_progress_updates_the_same_response_without_repeating_unchanged_state(dispatch, guest):
    states = iter([
        {"status": "pending", "queue_ahead": 3},
        {"status": "pending", "queue_ahead": 3},
        {"status": "pending", "queue_ahead": 1},
        {"status": "pending", "queue_ahead": 1},
        {"status": "running"}, {"status": "running"},
        {"status": "done", "result": RESULT},
    ])

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json=next(states))

    session, requests = dispatch(make_update(guest=guest), respond=respond)

    assert [request.method for request in requests] == ["POST"] + ["GET"] * 7
    edits = methods(session, "editMessageText")
    assert [edit.text for edit in edits] == [
        "В очереди. Перед вами запросов: 3.", "В очереди. Перед вами запросов: 1.",
        "Проверяю изображение...", None,
    ]
    assert all(edit.rich_message is None for edit in edits[:-1])
    assert "Вероятная ИИ-генерация" in edits[-1].rich_message.markdown
    assert len(methods(session, "sendMessage")) == int(not guest)
    assert len(methods(session, "answerGuestQuery")) == int(guest)
    for edit in edits:
        if guest:
            assert edit.inline_message_id == "guest-result"
            assert edit.chat_id is None and edit.message_id is None
        else:
            assert edit.chat_id == -10001 and edit.message_id == 77
            assert edit.inline_message_id is None


def test_already_running_job_keeps_initial_progress_until_final_report(dispatch):
    states = iter([{"status": "running"}, {"status": "running"}, {"status": "done", "result": RESULT}])

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json=next(states))

    session, requests = dispatch(make_update(), respond=respond)

    assert [request.method for request in requests] == ["POST", "GET", "GET", "GET"]
    edits = methods(session, "editMessageText")
    assert len(edits) == 1 and edits[0].rich_message is not None


@pytest.mark.parametrize("queue_fields,expected", [
    ({}, "В очереди..."),
    ({"queue_position": None}, "В очереди..."),
    ({"queue_position": True}, "В очереди..."),
    ({"queue_position": -1}, "В очереди..."),
    ({"queue_position": 0}, "В очереди..."),
    ({"queue_position": 1.5}, "В очереди..."),
    ({"queue_position": "2"}, "В очереди..."),
    ({"queue_ahead": 0, "queue_position": 2}, "В очереди. Перед вами запросов: 0."),
    ({"queue_ahead": True, "queue_position": 4}, "Позиция в очереди: 4."),
    ({"queue_ahead": -1, "queue_position": 3}, "Позиция в очереди: 3."),
    ({"queue_position": 1}, "Позиция в очереди: 1."),
])
def test_queue_fields_use_valid_ahead_count_then_legacy_rank_then_generic_progress(dispatch, queue_fields, expected):
    states = iter([{"status": "pending", **queue_fields}, {"status": "done", "result": RESULT}])

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json=next(states))

    session, _ = dispatch(make_update(), respond=respond)
    edits = methods(session, "editMessageText")

    assert [edit.text for edit in edits] == [expected, None]
    assert edits[-1].rich_message is not None


@pytest.mark.parametrize("error,guest,outcome", [
    ("telegram", False, "done"), ("client", True, "done"),
    ("telegram", True, "error"), ("client", False, "error"),
    ("timeout", False, "done"),
])
def test_failed_progress_edit_does_not_abort_analysis_or_final_response(dispatch, caplog, error, guest, outcome):
    states = iter([{"status": "pending", "queue_ahead": 2},
                   {"status": "pending", "queue_ahead": 2},
                   {"status": outcome, "result": RESULT, "error": "Не удалось выполнить проверку."}])

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json=next(states))

    session, requests = dispatch(make_update(guest=guest), respond=respond,
                                 session=TelegramSession(edit_error_once=error))
    edits = methods(session, "editMessageText")

    assert [request.method for request in requests] == ["POST", "GET", "GET", "GET"]
    assert len(edits) == 3
    assert [edit.text for edit in edits[:2]] == ["В очереди. Перед вами запросов: 2."] * 2
    if outcome == "done":
        assert edits[-1].text is None and edits[-1].rich_message is not None
    else:
        assert edits[-1].text == "Не удалось выполнить проверку." and edits[-1].rich_message is None
    assert "private progress URL" not in caplog.text


@pytest.mark.parametrize("retry_after", [False, True])
def test_progress_cooldown_suppresses_edits_without_delaying_polling_or_final_report(
        dispatch, monkeypatch, retry_after):
    if not retry_after:
        monkeypatch.setattr(bot_app, "PROGRESS_INTERVAL", 3600)
    states = iter([
        {"status": "pending", "queue_ahead": 4},
        {"status": "pending", "queue_ahead": 3},
        {"status": "running"}, {"status": "done", "result": RESULT},
    ])

    def respond(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": JOB_ID})
        return httpx.Response(200, json=next(states))

    session, requests = dispatch(make_update(), respond=respond,
                                 session=TelegramSession(edit_error_once="retry_after" if retry_after else None))
    edits = methods(session, "editMessageText")

    assert [request.method for request in requests] == ["POST", "GET", "GET", "GET", "GET"]
    assert len(edits) == 2 and edits[0].text == "В очереди. Перед вами запросов: 4."
    assert edits[-1].text is None and edits[-1].rich_message is not None


def test_final_report_retries_telegram_retry_after_once(dispatch, monkeypatch):
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(bot_app.asyncio, "sleep", sleep)
    session, requests = dispatch(make_update(guest=True),
                                 session=TelegramSession(edit_error_once="retry_after"))
    edits = methods(session, "editMessageText")

    assert [request.method for request in requests] == ["POST", "GET"]
    assert delays == [5]
    assert len(edits) == 2 and all(edit.rich_message is not None for edit in edits)
    assert all(edit.inline_message_id == "guest-result" for edit in edits)
    assert edits[-1].rich_message.markdown == bot_app.format_result(RESULT)
    assert len(methods(session, "answerGuestQuery")) == 1


@pytest.mark.parametrize("guest", [False, True])
@pytest.mark.parametrize("detail", [
    "Очередь заполнена. Повторите позже.",
    "Ваше изображение уже в очереди или обрабатывается. Дождитесь результата.",
])
def test_queue_limit_rejection_replaces_initial_progress_once_without_polling_or_retry(dispatch, guest, detail):

    def respond(request):
        assert request.method == "POST"
        headers = {"Retry-After": "2"} if detail.startswith("Очередь заполнена") else {}
        return httpx.Response(429, json={"detail": detail}, headers=headers)

    session, requests = dispatch(make_update(guest=guest), respond=respond)
    edits = methods(session, "editMessageText")

    assert [request.method for request in requests] == ["POST"]
    assert len(edits) == 1 and edits[0].text == detail and edits[0].rich_message is None
    assert len(methods(session, "sendMessage")) == int(not guest)
    assert len(methods(session, "answerGuestQuery")) == int(guest)
    if guest:
        assert edits[0].inline_message_id == "guest-result" and edits[0].chat_id is None
    else:
        assert edits[0].chat_id == -10001 and edits[0].message_id == 77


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
    assert "слишком много времени" in methods(session, "editMessageText")[-1].text
    assert methods(session, "editMessageText")[-1].rich_message is None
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


def test_result_formatting_collapses_table_with_sorted_and_highlighted_scores():
    text = bot_app.format_result(RESULT)

    assert text.startswith("# Вероятная ИИ-генерация")
    assert "Non Slop" not in text
    assert "**Область возможных изменений:** 12.5 %" in text
    assert "Площадь маски не означает" not in text
    assert "**Вероятный тип обработки:** Правка с помощью ИИ." in text
    visible, details = text.split("<details><summary>Оценки вариантов</summary>\n\n")
    assert "Вероятный тип обработки" in visible and "|" not in visible
    assert text.endswith("\n\n</details>")
    assert "<details open" not in text
    table = [line for line in details.splitlines() if line.startswith("|")]
    assert table[0] == "| Тип обработки | Оценка модели |"
    assert table[2:] == [
        "| **Правка с помощью ИИ** | **60.0 %** |",
        "| Генерация ИИ | 20.0 % |",
        "| Photoshop или аналогичный редактор | 10.0 % |",
        "| Без ИИ-изменений | 10.0 % |",
    ]
    assert "<footer>" not in details


def test_non_ai_attribution_reports_uncertain_source_without_hiding_ai_verdict_or_scores():
    text = bot_app.format_result({**RESULT, "attribution_status": "disagrees", "edit_source": {
        "label": "non-ai", "probabilities": {
            "ps": 0.1, "flux1dev": 0.2, "flux1filldev": 0.1, "non-ai": 0.6}}})

    assert text.startswith("# Вероятная ИИ-генерация")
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

    assert text.startswith("# Вероятная ИИ-генерация")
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

    assert text.startswith("# Вероятно, настоящее изображение")
    assert "Область возможных изменений меньше" not in text
    assert "Модель предполагает" not in text
    assert "считается настоящим" not in text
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
    assert text.startswith("# Вероятная ИИ-генерация" if area >= 0.01 else "# Вероятно, настоящее изображение")
    assert "Площадь маски не означает" not in text
    assert expected in text


@pytest.mark.parametrize("area", [0.01, 0.01000001])
def test_area_at_or_above_one_percent_selects_model_prediction_even_with_old_verdict(area):
    text = bot_app.format_result({**RESULT, "manipulated": False, "area_fraction": area})

    assert text.startswith("# Вероятная ИИ-генерация")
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

    assert report.replace(f"\n\n{PREVIEW_MARKDOWN}", "", 1) == bot_app.format_result(result)
    assert report.startswith("# Вероятная ИИ-генерация" if area >= 0.01 else "# Вероятно, настоящее изображение")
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
