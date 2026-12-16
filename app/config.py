"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Palm Grove complaint API."""

    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout_seconds: float
    max_tool_calls: int
    township_path: Path
    db_path: Path
    stt_base_url: str
    stt_api_key: str
    stt_model: str


def get_settings() -> Settings:
    """Read fresh settings from environment variables."""
    llm_base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    llm_model = os.getenv("LLM_MODEL", "").strip()
    llm_api_key = os.getenv("LLM_API_KEY", "").strip()
    township_env = os.getenv("TOWNSHIP_DATA_PATH", "").strip()
    db_env = os.getenv("DB_PATH", "").strip()

    return Settings(
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        max_tool_calls=int(os.getenv("MAX_TOOL_CALLS", "5")),
        township_path=Path(township_env) if township_env else PROJECT_ROOT / "township.json",
        db_path=Path(db_env) if db_env else PROJECT_ROOT / "palmgrove.db",
        stt_base_url=os.getenv("STT_BASE_URL", "").strip().rstrip("/") or llm_base_url,
        stt_api_key=os.getenv("STT_API_KEY", "").strip() or llm_api_key,
        stt_model=os.getenv("STT_MODEL", "whisper-large-v3-turbo").strip(),
    )
