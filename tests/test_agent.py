from app.agent import FALLBACK_BUSY, FALLBACK_STEPS, Agent
from app.llm import LLMReply, ToolCall
from tests.conftest import FakeLLM, call, say


def make_agent(tools, replies, **kw):
    llm = FakeLLM(replies)
    return Agent(llm, tools, **kw), llm


def test_plain_answer_without_tools(tools):
    agent, llm = make_agent(tools, [say("Hello! How can I help?")])
    r = agent.run("s1", "hi")
    assert r.reply == "Hello! How can I help?" and r.tool_calls == []


def test_system_prompt_contains_todays_date(tools):
    agent, llm = make_agent(tools, [say("ok")])
    agent.run("s1", "hi")
    system = llm.calls[0][0]
    assert "Monday, 2026-12-14" in system


def test_tool_call_then_final_answer(tools):
    agent, llm = make_agent(tools, [
        call("get_order_status", order_id="ORD-1001", email="aaditya@example.com"),
        say("Your headphones have shipped and arrive on 2026-12-15."),
    ])
    r = agent.run("s1", "where is ORD-1001? aaditya@example.com")

    assert "shipped" in r.reply
    assert [t["name"] for t in r.tool_calls] == ["get_order_status"]
    assert r.tool_calls[0]["result"]["ok"] is True

    # The second model call must have received the tool result.
    second_call_messages = llm.calls[1][1]
    assert second_call_messages[-1]["role"] == "tool"
    assert second_call_messages[-1]["result"]["status"] == "shipped"


def test_booking_request_does_not_book_anything(tools):
    agent, _ = make_agent(tools, [
        call("check_availability", date="2026-12-15"),
        call("request_booking", customer_name="Aaditya Gupta", date="2026-12-15", time="11:00", reason="Product demo"),
        say("I've prepared the booking. Press Confirm to finish."),
    ])
    r = agent.run("s1", "book me tomorrow at 11 for a product demo, I'm Aaditya Gupta")
    assert [t["name"] for t in r.tool_calls] == ["check_availability", "request_booking"]
    assert r.tool_calls[1]["result"]["pending"] is True
    # The slot is still free: the model alone cannot book.
    assert "11:00" in tools.execute("check_availability", {"date": "2026-12-15"})["free_slots"]


def test_tool_error_goes_back_to_model_which_can_recover(tools):
    agent, llm = make_agent(tools, [
        call("check_availability", date="tomorrow"),                 # model makes a mistake
        call("check_availability", date="2026-12-15"),               # sees the error, fixes it
        say("Tomorrow has 6 free slots."),
    ])
    r = agent.run("s1", "what's free tomorrow?")
    assert r.tool_calls[0]["result"]["error"] == "invalid_arguments"
    assert r.tool_calls[1]["result"]["ok"] is True
    assert r.reply == "Tomorrow has 6 free slots."


def test_parallel_tool_calls_are_all_executed(tools):
    both = LLMReply(tool_calls=[
        ToolCall("check_availability", {"date": "2026-12-15"}),
        ToolCall("check_availability", {"date": "2026-12-16"}),
    ])
    agent, llm = make_agent(tools, [both, say("Both days are open.")])
    r = agent.run("s1", "free on the 15th and 16th?")
    assert len(r.tool_calls) == 2
    last = llm.calls[1][1]
    assert [m["role"] for m in last[-2:]] == ["tool", "tool"]


def test_step_limit_stops_a_looping_model(tools):
    looping = [call("check_availability", date="2026-12-15") for _ in range(10)]
    agent, llm = make_agent(tools, looping, max_steps=3)
    r = agent.run("s1", "loop")
    assert r.reply == FALLBACK_STEPS
    assert len(llm.calls) == 3          # stopped at the cap, did not run 10 times


def test_llm_failure_returns_friendly_message_and_keeps_history_clean(tools):
    agent, llm = make_agent(tools, [RuntimeError("API down"), say("Back again!")])
    r = agent.run("s1", "hello")
    assert r.reply == FALLBACK_BUSY
    assert agent.sessions["s1"] == []                      # failed turn not stored

    r2 = agent.run("s1", "hello again")
    assert r2.reply == "Back again!"
    # The retry's history contains only the new user message.
    assert [m["role"] for m in llm.calls[1][1]] == ["user"]


def test_empty_model_reply_gets_fallback(tools):
    agent, _ = make_agent(tools, [say("")])
    assert agent.run("s1", "hi").reply == FALLBACK_STEPS


def test_memory_is_sent_on_the_next_message(tools):
    agent, llm = make_agent(tools, [say("What date?"), say("Booked.")])
    agent.run("s1", "I want an appointment")
    agent.run("s1", "the 15th")
    roles = [m["role"] for m in llm.calls[1][1]]
    assert roles == ["user", "assistant", "user"]


def test_sessions_are_isolated(tools):
    agent, llm = make_agent(tools, [say("a"), say("b")])
    agent.run("alice", "my secret is 1234")
    agent.run("bob", "hi")
    bob_messages = llm.calls[1][1]
    assert all("1234" not in str(m) for m in bob_messages)


def test_history_is_trimmed_by_whole_turns(tools):
    replies = []
    for i in range(4):
        replies += [call("check_availability", date="2026-12-15"), say(f"answer {i}")]
    agent, llm = make_agent(tools, replies, max_turns=2)
    for i in range(4):
        agent.run("s1", f"question {i}")
    turns = agent.sessions["s1"]
    assert len(turns) == 2
    for turn in turns:                                      # every kept turn is complete
        assert turn[0]["role"] == "user" and turn[-1]["role"] == "assistant"
        assert sum(m["role"] == "tool" for m in turn) == 1
