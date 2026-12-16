from datetime import date

import pytest

from app import tools as tools_module
from app.db import Database
from app.llm import LLMReply, ToolCall
from app.tools import Tools

# Monday 14 Dec 2026. Sunday is the 13th, Saturday the 12th.
FROZEN_TODAY = date(2026, 12, 14)


@pytest.fixture(autouse=True)
def frozen_today(monkeypatch):
    monkeypatch.setattr(tools_module, "today", lambda: FROZEN_TODAY)
    # agent.py imported `today` by name, so patch that reference too.
    import app.agent as agent_module
    monkeypatch.setattr(agent_module, "today", lambda: FROZEN_TODAY)


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "test.db"))


@pytest.fixture
def tools(db):
    return Tools(db)


class FakeLLM:
    """Returns pre-written replies in order and records what it was sent.

    Lets us test the agent loop without any network call or API key.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []  # (system, messages) for each generate() call

    def generate(self, system, messages, tools):
        self.calls.append((system, list(messages)))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def say(text):
    return LLMReply(text=text)


def call(name, **args):
    return LLMReply(tool_calls=[ToolCall(name=name, args=args)])


def book(tools, args, session_id="test-session"):
    """Complete a booking the way a real customer does: request, then confirm."""
    requested = tools.execute("request_booking", args, session_id=session_id)
    if not requested["ok"]:
        return requested
    return tools.confirm_booking(session_id, requested["token"])
