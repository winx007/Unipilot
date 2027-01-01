"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _resolve_path(raw: str, default_rel: str) -> Path:
    val = (raw or "").strip() or default_rel
    p = Path(val)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass(frozen=True)
class Settings:
    """Central runtime configuration for the AI Study Scheduler."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "openai").strip()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:20128/v1").strip()
    llm_model: str = os.getenv("LLM_MODEL", "agnes/agnes-3.0-flash").strip()
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    ).strip()

    data_dir: Path = _resolve_path(os.getenv("DATA_DIR", ""), "data")
    db_path: Path = _resolve_path(os.getenv("DB_PATH", ""), "data/study_scheduler.db")
    upload_dir: Path = _resolve_path(os.getenv("UPLOAD_DIR", ""), "data/uploads")
    summary_dir: Path = _resolve_path(os.getenv("SUMMARY_DIR", ""), "data/summaries")
    vector_dir: Path = _resolve_path(os.getenv("VECTOR_DIR", ""), "data/vector_store")

    def ensure_directories(self) -> None:
        """Create required storage directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.db_path.parent,
            self.upload_dir,
            self.summary_dir,
            self.vector_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
