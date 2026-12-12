"""LLM abstraction.

The agent loop talks to the small `LLM` interface below and never imports the
Gemini SDK. That gives two benefits you can mention in an interview:

* Tests use a scripted fake model, so they are free, fast and deterministic.
* Switching to another provider means writing one new adapter class.

Messages use a neutral format:
  {"role": "user", "text": "..."}
  {"role": "assistant", "text": "...", "tool_calls": [ToolCall, ...], "raw": <provider object>}
  {"role": "tool", "name": "tool_name", "result": {...}}
"""

from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import types


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # provider-specific object, kept so it can be sent back unchanged


class LLM(Protocol):
    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMReply: ...


def to_gemini_contents(messages: list[dict]) -> list[types.Content]:
    """Convert neutral messages into Gemini `Content` objects.

    Two details matter:
    * All tool results that answer one model turn must be sent together in a
      single user Content, so consecutive tool messages are merged.
    * Newer Gemini models attach hidden "thought signatures" to function calls
      and expect them back. We therefore resend the model's original Content
      (`raw`) untouched whenever we have it, instead of rebuilding it.
    """
    contents: list[types.Content] = []
    pending_results: list[types.Part] = []

    def flush():
        if pending_results:
            contents.append(types.Content(role="user", parts=list(pending_results)))
            pending_results.clear()

    for m in messages:
        role = m["role"]
        if role == "tool":
            pending_results.append(
                types.Part.from_function_response(name=m["name"], response=m["result"])
            )
            continue

        flush()
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=m["text"])]))
        elif role == "assistant":
            if m.get("raw") is not None:
                contents.append(m["raw"])
                continue
            parts = []
            if m.get("text"):
                parts.append(types.Part(text=m["text"]))
            for call in m.get("tool_calls", []):
                parts.append(types.Part(function_call=types.FunctionCall(name=call.name, args=call.args)))
            contents.append(types.Content(role="model", parts=parts))
    flush()
    return contents


def parse_response(response) -> LLMReply:
    """Turn a Gemini response into an LLMReply, tolerating blocked/empty replies."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates or candidates[0].content is None or not candidates[0].content.parts:
        return LLMReply(text="")

    content = candidates[0].content
    texts, calls = [], []
    for part in content.parts:
        if getattr(part, "thought", False):
            continue  # internal reasoning, never shown to the user
        if part.function_call is not None:
            calls.append(ToolCall(name=part.function_call.name, args=dict(part.function_call.args or {})))
        elif part.text:
            texts.append(part.text)
    return LLMReply(text="".join(texts).strip(), tool_calls=calls, raw=content)


class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMReply:
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=tools)],
            # We run the tool loop ourselves so every step is visible and testable.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=to_gemini_contents(messages),
            config=config,
        )
        return parse_response(response)
