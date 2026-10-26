import httpx
import pytest
from fastapi.testclient import TestClient

from services.api import app as gateway


@pytest.fixture
def config_client(monkeypatch):
    def make(respond):
        original = httpx.AsyncClient
        monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(respond)))
        return TestClient(gateway.app)
    return make


def test_config_reads_only_cached_public_bot_metadata(config_client, monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "secret-not-for-the-site")
    requests = []

    def respond(request):
        requests.append(request)
        assert str(request.url) == "http://bot:8002/info"
        assert request.extensions["timeout"]["connect"] == 1
        return httpx.Response(200, json={"username": "NonSlopBot"})

    with config_client(respond) as client:
        for _ in range(2):
            response = client.get("/api/config")
            assert response.status_code == 200
            assert response.json() == {"telegram_url": "https://t.me/NonSlopBot"}
            assert response.headers["cache-control"] == "no-store"
            assert "secret" not in response.text
    assert len(requests) == 2


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
def test_config_hides_link_when_bot_is_not_running(config_client, error):
    def respond(request):
        raise error("bot unavailable", request=request)

    with config_client(respond) as client:
        response = client.get("/api/config")
    assert response.status_code == 200
    assert response.json() == {"telegram_url": None}


@pytest.mark.parametrize("payload", [None, [], "NonSlopBot", {}, {"username": None},
                                    {"username": 123}, {"username": ""},
                                    {"username": "bot"}, {"username": "x" * 33},
                                    {"username": "NonSlopBot\n"},
                                    {"username": "NonSlopBot?start=anything"},
                                    {"username": "../other-host"}])
def test_config_rejects_invalid_metadata(config_client, payload):
    with config_client(lambda request: httpx.Response(200, json=payload)) as client:
        assert client.get("/api/config").json() == {"telegram_url": None}


@pytest.mark.parametrize("status", [401, 500])
def test_config_hides_link_on_bot_http_error(config_client, status):
    with config_client(lambda request: httpx.Response(status, json={"username": "NonSlopBot"})) as client:
        assert client.get("/api/config").json() == {"telegram_url": None}


def test_config_hides_link_on_invalid_json(config_client):
    with config_client(lambda request: httpx.Response(200, text="not JSON")) as client:
        assert client.get("/api/config").json() == {"telegram_url": None}
