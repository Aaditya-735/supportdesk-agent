import dataclasses

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.agent import Agent
from tests.conftest import FakeLLM, call, say


@pytest.fixture
def client(tools):
    def make(replies):
        agent = Agent(FakeLLM(replies), tools)
        main.app.dependency_overrides[main.get_agent] = lambda: agent
        return TestClient(main.app)
    yield make
    main.app.dependency_overrides.clear()


def test_health():
    assert TestClient(main.app).get("/health").json() == {"status": "healthy"}


def test_home_page_is_served():
    r = TestClient(main.app).get("/")
    assert r.status_code == 200 and "SupportDesk" in r.text


def test_chat_returns_reply_and_tool_trace(client):
    c = client([call("check_availability", date="2026-12-15"), say("All free.")])
    r = c.post("/chat", json={"session_id": "s1", "message": "free tomorrow?"})
    body = r.json()
    assert r.status_code == 200 and body["reply"] == "All free."
    assert body["tool_calls"][0]["name"] == "check_availability"


@pytest.mark.parametrize("payload", [
    {"session_id": "s1", "message": ""},
    {"session_id": "", "message": "hi"},
    {"session_id": "s1", "message": "x" * 2001},
    {"message": "hi"},
])
def test_chat_validates_input(client, payload):
    assert client([]).post("/chat", json=payload).status_code == 422


def test_unexpected_error_becomes_clean_500(client, monkeypatch):
    c = client([say("unused")])
    monkeypatch.setattr(Agent, "run", lambda self, s, m: (_ for _ in ()).throw(RuntimeError("boom")))
    r = c.post("/chat", json={"session_id": "s1", "message": "hi"})
    assert r.status_code == 500 and "boom" not in r.text


def test_missing_api_key_gives_503(monkeypatch):
    monkeypatch.setattr(main, "_agent", None)
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, google_api_key=""))
    r = TestClient(main.app).post("/chat", json={"session_id": "s1", "message": "hi"})
    assert r.status_code == 503
