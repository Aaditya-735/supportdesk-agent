from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agent import Agent
from app.config import settings
from app.core_logger import logger
from app.db import Database
from app.llm import GeminiLLM
from app.tools import Tools

app = FastAPI(title="SupportDesk Agent", version="1.0.0")

_agent: Agent | None = None


def get_agent() -> Agent:
    """Build the agent on first use, so the server starts even without an API key."""
    global _agent
    if _agent is None:
        if not settings.google_api_key:
            raise HTTPException(status_code=503, detail="GOOGLE_API_KEY is not configured on the server.")
        llm = GeminiLLM(settings.google_api_key, settings.gemini_model)
        _agent = Agent(llm, Tools(Database(settings.db_path)))
    return _agent


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[dict]


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, agent: Agent = Depends(get_agent)):
    # A plain `def` route: FastAPI runs it in a worker thread, so the blocking
    # Gemini call does not freeze the event loop.
    try:
        result = agent.run(request.session_id, request.message.strip())
    except Exception:
        logger.exception("Unhandled agent error")
        raise HTTPException(status_code=500, detail="Internal error")
    return ChatResponse(reply=result.reply, tool_calls=result.tool_calls)


STATIC = Path(__file__).resolve().parent.parent / "static"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
