import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp.test_utils import make_mocked_request

from services.bot import app as bot_app


@pytest.mark.parametrize("failure", [None, "lookup", "commands", "listen", "polling"])
def test_bot_info_uses_startup_username_and_cleans_up(monkeypatch, failure):
    token = "test-only-token"
    monkeypatch.setenv("BOT_TOKEN", token)
    bot = MagicMock()
    bot.__aenter__.return_value = bot
    bot.me = AsyncMock(return_value=SimpleNamespace(
        username="NonSlopBot", supports_guest_queries=True))
    bot.set_my_commands = AsyncMock()
    monkeypatch.setattr(bot_app, "Bot", lambda **kwargs: bot)
    runner = SimpleNamespace(setup=AsyncMock(), cleanup=AsyncMock())

    def make_runner(app, **kwargs):
        runner.app = app
        return runner

    monkeypatch.setattr(bot_app.web, "AppRunner", make_runner)

    async def listen():
        bot.me.assert_awaited_once()
        bot.set_my_commands.assert_awaited_once()
        if failure == "listen":
            raise RuntimeError(failure)

    site = MagicMock(return_value=SimpleNamespace(start=AsyncMock(side_effect=listen)))
    monkeypatch.setattr(bot_app.web, "TCPSite", site)

    async def poll(*args, **kwargs):
        site.assert_called_once_with(runner, "0.0.0.0", 8002)
        for _ in range(3):
            request = make_mocked_request("GET", "/info", app=runner.app)
            match = await runner.app.router.resolve(request)
            response = await match.handler(request)
            assert json.loads(response.text) == {"username": "NonSlopBot"}
            assert token not in response.text
        bot.me.assert_awaited_once()
        if failure == "polling":
            raise RuntimeError(failure)

    dispatcher = SimpleNamespace(include_router=MagicMock(), start_polling=AsyncMock(side_effect=poll))
    monkeypatch.setattr(bot_app, "Dispatcher", lambda: dispatcher)
    if failure == "lookup":
        bot.me.side_effect = RuntimeError(failure)
    if failure == "commands":
        bot.set_my_commands.side_effect = RuntimeError(failure)

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            asyncio.run(bot_app.main())
    else:
        asyncio.run(bot_app.main())

    if failure in {"lookup", "commands"}:
        site.assert_not_called()
        runner.setup.assert_not_awaited()
        runner.cleanup.assert_not_awaited()
    else:
        runner.setup.assert_awaited_once()
        runner.cleanup.assert_awaited_once()
    if failure in {"lookup", "commands", "listen"}:
        dispatcher.start_polling.assert_not_awaited()
