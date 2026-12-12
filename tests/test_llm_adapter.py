"""Offline tests for the Gemini adapter: no network, we build SDK objects by hand."""

from google.genai import types

from app.llm import ToolCall, parse_response, to_gemini_contents


def test_roles_and_order():
    messages = [
        {"role": "user", "text": "hi"},
        {"role": "assistant", "text": "", "tool_calls": [ToolCall("check_availability", {"date": "2026-12-15"})]},
        {"role": "tool", "name": "check_availability", "result": {"ok": True}},
        {"role": "assistant", "text": "Free all day."},
    ]
    contents = to_gemini_contents(messages)
    assert [c.role for c in contents] == ["user", "model", "user", "model"]
    assert contents[1].parts[0].function_call.name == "check_availability"
    assert contents[2].parts[0].function_response.name == "check_availability"


def test_consecutive_tool_results_are_merged_into_one_content():
    messages = [
        {"role": "user", "text": "two days"},
        {"role": "assistant", "text": "", "tool_calls": [ToolCall("a", {}), ToolCall("b", {})]},
        {"role": "tool", "name": "a", "result": {"ok": True}},
        {"role": "tool", "name": "b", "result": {"ok": True}},
    ]
    contents = to_gemini_contents(messages)
    assert len(contents) == 3
    assert len(contents[2].parts) == 2


def test_raw_model_content_is_resent_untouched():
    raw = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="a", args={}))])
    messages = [
        {"role": "user", "text": "x"},
        {"role": "assistant", "text": "", "tool_calls": [ToolCall("a", {})], "raw": raw},
    ]
    assert to_gemini_contents(messages)[1] is raw


def _response(parts):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


def test_parse_text_response():
    r = parse_response(_response([types.Part(text="Hello")]))
    assert r.text == "Hello" and r.tool_calls == []


def test_parse_function_call_response():
    r = parse_response(_response([
        types.Part(function_call=types.FunctionCall(name="book_appointment", args={"time": "10:00"}))
    ]))
    assert r.tool_calls[0].name == "book_appointment"
    assert r.tool_calls[0].args == {"time": "10:00"}
    assert r.raw is not None


def test_thought_parts_are_hidden():
    r = parse_response(_response([types.Part(text="secret reasoning", thought=True), types.Part(text="Visible")]))
    assert r.text == "Visible"


def test_blocked_or_empty_response_is_safe():
    assert parse_response(types.GenerateContentResponse(candidates=[])).text == ""
    assert parse_response(types.GenerateContentResponse()).text == ""
