"""Settings read from environment variables (or a .env file)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    # Use the same model name that works in your MedSaarthi project.
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
    db_path: str = os.getenv("DB_PATH", "supportdesk.db")
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "5"))
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))


settings = Settings()
