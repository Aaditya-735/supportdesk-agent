"""Tests for the two-step booking flow.

The rule being tested: the model can only PROPOSE a booking. Only the
customer's Confirm button (the /confirm endpoint) can create one.
"""

import pytest
from fastapi.testclient import TestClient

import app.main as main
import app.tools as tools_module
from app.agent import Agent
from app.tools import TOOL_DECLARATIONS
from datetime import datetime, timedelta, timezone
from tests.conftest import FakeLLM, call, say

BOOK = {"customer_name": "Aaditya Gupta", "date": "2026-12-15", "time": "10:00", "reason": "Demo"}


def free_slots(tools, day="2026-12-15"):
    return tools.execute("check_availability", {"date": day})["free_slots"]


# ---------- step 1: request ----------

def test_request_returns_a_pending_token_and_books_nothing(tools):
    r = tools.execute("request_booking", BOOK, session_id="s1")
    assert r["ok"] is True and r["pending"] is True
    assert isinstance(r["token"], str) and len(r["token"]) >= 8
    assert r["summary"]["time"] == "10:00"
    assert "10:00" in free_slots(tools)            # still free: nothing was booked


def test_request_needs_a_session(tools):
    assert tools.execute("request_booking", BOOK)["ok"] is False


def test_request_refuses_a_slot_that_is_already_taken(tools):
    first = tools.execute("request_booking", BOOK, session_id="s1")
    tools.confirm_booking("s1", first["token"])
    r = tools.execute("request_booking", BOOK, session_id="s2")
    assert r["error"] == "slot_taken" and "10:00" not in r["free_slots"]


def test_request_keeps_the_old_validation(tools):
    assert tools.execute("request_booking", {**BOOK, "date": "2026-12-01"}, session_id="s")["error"] == "date_in_past"
    assert tools.execute("request_booking", {**BOOK, "date": "2026-12-20"}, session_id="s")["error"] == "closed"
    assert tools.execute("request_booking", {**BOOK, "time": "13:30"}, session_id="s")["error"] == "invalid_arguments"


def test_tokens_are_unique(tools):
    tokens = {tools.execute("request_booking", {**BOOK, "time": "10:00"}, session_id=f"s{i}")["token"] for i in range(50)}
    assert len(tokens) == 50


# ---------- step 2: confirm ----------

def test_confirm_creates_the_appointment(tools):
    token = tools.execute("request_booking", BOOK, session_id="s1")["token"]
    r = tools.confirm_booking("s1", token)
    assert r["ok"] is True and r["appointment_id"] == 1 and r["time"] == "10:00"
    assert "10:00" not in free_slots(tools)


def test_token_works_only_once(tools):
    token = tools.execute("request_booking", BOOK, session_id="s1")["token"]
    assert tools.confirm_booking("s1", token)["ok"] is True
    assert tools.confirm_booking("s1", token)["error"] == "already_confirmed"


def test_token_is_bound_to_its_session(tools):
    token = tools.execute("request_booking", BOOK, session_id="alice")["token"]
    assert tools.confirm_booking("mallory", token)["error"] == "not_found"
    assert "10:00" in free_slots(tools)            # nothing happened
    assert tools.confirm_booking("alice", token)["ok"] is True   # the owner still can


def test_unknown_token(tools):
    assert tools.confirm_booking("s1", "deadbeef")["error"] == "not_found"


def test_token_expires(tools, monkeypatch):
    token = tools.execute("request_booking", BOOK, session_id="s1")["token"]
    later = datetime.now(timezone.utc) + timedelta(minutes=11)
    monkeypatch.setattr(tools_module, "utcnow", lambda: later)
    assert tools.confirm_booking("s1", token)["error"] == "expired"
    assert "10:00" in free_slots(tools)


def test_token_still_valid_just_before_expiry(tools, monkeypatch):
    token = tools.execute("request_booking", BOOK, session_id="s1")["token"]
    soon = datetime.now(timezone.utc) + timedelta(minutes=9)
    monkeypatch.setattr(tools_module, "utcnow", lambda: soon)
    assert tools.confirm_booking("s1", token)["ok"] is True


def test_two_customers_request_the_same_slot_only_first_confirm_wins(tools):
    a = tools.execute("request_booking", BOOK, session_id="alice")["token"]
    b = tools.execute("request_booking", BOOK, session_id="bob")["token"]   # both saw it free
    assert tools.confirm_booking("alice", a)["ok"] is True
    assert tools.confirm_booking("bob", b)["error"] == "slot_taken"


# ---------- the model must not be able to commit ----------

def test_model_cannot_call_confirm_or_the_old_booking_tool(tools):
    token = tools.execute("request_booking", BOOK, session_id="s1")["token"]
    assert tools.execute("confirm_booking", {"token": token}, session_id="s1")["error"] == "unknown_tool"
    assert tools.execute("book_appointment", BOOK, session_id="s1")["error"] == "unknown_tool"
    assert "10:00" in free_slots(tools)


def test_declarations_do_not_offer_a_way_to_commit():
    names = {d["name"] for d in TOOL_DECLARATIONS}
    assert "request_booking" in names
    assert not names & {"confirm_booking", "book_appointment"}


# ---------- agent level ----------

def test_agent_binds_the_token_to_the_chat_session(tools):
    llm = FakeLLM([call("request_booking", **BOOK), say("Press Confirm.")])
    agent = Agent(llm, tools)
    r = agent.run("alice", "book 10:00 on the 15th")
    token = r.tool_calls[0]["result"]["token"]
    assert tools.confirm_booking("bob", token)["error"] == "not_found"
    assert tools.confirm_booking("alice", token)["ok"] is True


def test_remember_exchange_is_visible_to_the_model_next_turn(tools):
    llm = FakeLLM([say("Sure.")])
    agent = Agent(llm, tools)
    agent.remember_exchange("s1", "I pressed the Confirm button.", "Confirmed! Appointment 7.")
    agent.run("s1", "please cancel it")
    seen = [m.get("text") for m in llm.calls[0][1]]
    assert "Confirmed! Appointment 7." in seen
    assert [m["role"] for m in llm.calls[0][1]] == ["user", "assistant", "user"]


# ---------- HTTP level ----------

@pytest.fixture
def client(tools):
    def make(replies):
        agent = Agent(FakeLLM(replies), tools)
        main.app.dependency_overrides[main.get_agent] = lambda: agent
        return TestClient(main.app), agent
    yield make
    main.app.dependency_overrides.clear()


def test_chat_response_includes_pending_booking(client):
    c, _ = client([call("request_booking", **BOOK), say("Press Confirm to finish.")])
    body = c.post("/chat", json={"session_id": "s1", "message": "book 10:00"}).json()
    assert body["pending"]["token"] and body["pending"]["summary"]["date"] == "2026-12-15"


def test_chat_response_has_no_pending_when_nothing_requested(client):
    c, _ = client([say("Hello")])
    assert c.post("/chat", json={"session_id": "s1", "message": "hi"}).json()["pending"] is None


def test_confirm_endpoint_books_and_is_single_use(client, tools):
    c, _ = client([call("request_booking", **BOOK), say("Press Confirm.")])
    token = c.post("/chat", json={"session_id": "s1", "message": "book"}).json()["pending"]["token"]

    ok = c.post("/confirm", json={"session_id": "s1", "token": token}).json()
    assert ok["ok"] is True and "Appointment 1" in ok["message"]
    assert "10:00" not in free_slots(tools)

    again = c.post("/confirm", json={"session_id": "s1", "token": token}).json()
    assert again["ok"] is False


def test_confirm_endpoint_rejects_another_session(client, tools):
    c, _ = client([call("request_booking", **BOOK), say("Press Confirm.")])
    token = c.post("/chat", json={"session_id": "alice", "message": "book"}).json()["pending"]["token"]
    r = c.post("/confirm", json={"session_id": "mallory", "token": token}).json()
    assert r["ok"] is False
    assert "10:00" in free_slots(tools)


def test_confirm_endpoint_validates_input(client):
    c, _ = client([])
    assert c.post("/confirm", json={"session_id": "s1"}).status_code == 422
    assert c.post("/confirm", json={"session_id": "", "token": "x"}).status_code == 422


def test_model_learns_about_the_confirmation_on_the_next_message(client):
    c, agent = client([call("request_booking", **BOOK), say("Press Confirm."), say("Your appointment is 1.")])
    token = c.post("/chat", json={"session_id": "s1", "message": "book"}).json()["pending"]["token"]
    c.post("/confirm", json={"session_id": "s1", "token": token})
    c.post("/chat", json={"session_id": "s1", "message": "what's my appointment id?"})
    last_messages = agent.llm.calls[-1][1]
    assert any("Confirmed!" in str(m.get("text", "")) for m in last_messages)
