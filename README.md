# SupportDesk Agent

A customer-support AI agent that **decides for itself which tool to call** to check
orders, find free appointment slots, and book or cancel appointments. Built with
Gemini function calling, FastAPI and SQLite.

It follows the same pattern as production support agents: the model understands the
request, but **all real actions run through validated code**.

## How it works

```
 Browser (static/index.html)
        |  POST /chat {session_id, message}
        v
 FastAPI (app/main.py) ---> Agent loop (app/agent.py)
                                |  1. send conversation + tool list to the LLM
                                |  2. LLM answers in text, or asks to call tools
                                |  3. Tools.execute() validates and runs them
                                |  4. results go back to the LLM, repeat (max 5 steps)
                                v
                      LLM interface (app/llm.py) ---> Gemini
                                |
                      Tools (app/tools.py) ---> SQLite (app/db.py)
```

| File | Responsibility |
|---|---|
| `app/agent.py` | The loop, per-session memory, step cap, failure handling |
| `app/tools.py` | The 4 tools, Pydantic validation, tool declarations |
| `app/llm.py` | `LLM` interface and the Gemini adapter (the only file that knows the SDK) |
| `app/db.py` | SQLite schema, seed data, unique index against double booking |
| `app/main.py` | HTTP API and chat page |

## Tools

| Tool | Purpose | Protection |
|---|---|---|
| `get_order_status` | Look up an order | Needs order ID **and** matching email; wrong email and unknown order give the same answer |
| `check_availability` | Free slots on a date | Rejects past dates, Sundays, bad formats |
| `book_appointment` | Book a slot | Validated slot list; DB unique index prevents double booking |
| `cancel_appointment` | Cancel a booking | Needs the matching name |

Demo data: `ORD-1001` / `aaditya@example.com` (shipped), `ORD-1002` / `riya@example.com`
(processing), `ORD-1003` / `aaditya@example.com` (delivered).
Slots: 10:00, 11:00, 12:00, 14:00, 15:00, 16:00, Monday to Saturday.

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows (use source venv/bin/activate on Mac/Linux)
pip install -r requirements-dev.txt
copy .env.example .env           # then put your GOOGLE_API_KEY in .env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 and try:

- "Where is order ORD-1001? My email is aaditya@example.com"
- "What slots are free tomorrow?"
- "Book 11:00 tomorrow, I'm Aaditya Gupta, reason: product demo" then "yes, confirm"
- "Cancel appointment 1, name Aaditya Gupta"

Each tool call is shown in the chat, which makes the agent's decisions visible in demos.

With Docker: `docker build -t supportdesk .` then
`docker run -p 8000:8000 -e GOOGLE_API_KEY=your_key supportdesk`

## Tests

```bash
python -m pytest        # 54 tests, no API key needed
```

Gemini is replaced by a scripted fake model, so tests are free, fast and deterministic.
They cover every tool, the agent loop (tool errors, parallel calls, step limit, LLM
failure, memory, session isolation, history trimming), the Gemini message conversion,
and the HTTP API.

## Design decisions

- **The model proposes, code disposes.** Model output is treated like untrusted user input:
  every argument is validated and every tool returns structured errors instead of raising.
- **Run the loop ourselves.** Automatic function calling is disabled so each step is logged,
  capped, and testable.
- **Provider-neutral core.** The agent depends on a tiny `LLM` protocol, not the SDK.
- **Whole-turn memory trimming.** History is cut by complete turns so a tool result is never
  separated from its tool call.
- **Database-level safety.** A partial unique index makes double booking impossible even
  under concurrent requests.
- **Date awareness.** The current date is injected into the system prompt so "tomorrow"
  resolves correctly.

## Known limitations and next steps

- Memory and sessions live in process memory (use Redis for multiple workers).
- "Confirm before booking" is enforced by the prompt only. A stricter version would add a
  two-step tool with a confirmation token enforced in code.
- No authentication or rate limiting on the API.
- Order lookup uses email as proof of identity, which is fine for a demo but not for real
  customer data. Real systems use logged-in accounts.
- No streaming responses and no evaluation set with a real model yet.


Booking confirmation is now enforced in code (request, then a customer-triggered /confirm)
