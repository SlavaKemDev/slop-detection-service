import asyncio

from services.common import http


def test_upload_limit_rejects_before_parsing_and_releases_after_cancellation(monkeypatch):
    monkeypatch.setattr(http, "MAX_CONCURRENT_UPLOADS", 1)

    async def check():
        entered = asyncio.Event()
        calls = 0

        async def app(scope, receive, send):
            nonlocal calls
            calls += 1
            entered.set()
            await asyncio.Event().wait()

        async def receive():
            raise AssertionError("Rejected upload must not read the body")

        messages = []

        async def send(message):
            messages.append(message)

        middleware = http.UploadLimit(app)
        scope = {"type": "http", "method": "POST", "headers": []}
        first = asyncio.create_task(middleware(scope, receive, send))
        await asyncio.wait_for(entered.wait(), 1)
        try:
            await middleware(scope, receive, send)
            assert calls == 1
            assert messages[0]["status"] == 429
            assert dict(messages[0]["headers"])[b"retry-after"] == b"2"
        finally:
            first.cancel()
            try:
                await first
            except asyncio.CancelledError:
                pass
        assert middleware.active_uploads == 0

    asyncio.run(check())
