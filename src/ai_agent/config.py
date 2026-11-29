from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Centralized application configuration loaded from `.env`.
    Uses `extra="ignore"` so auxiliary SDK variables (such as `LOGFIRE_SEND_TO_LOGFIRE`)
    never trigger Pydantic validation errors at FastAPI startup.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Required PostgreSQL connection string and Google AI Studio API key
    database_url: str = Field(..., alias="DATABASE_URL")
    gemini_api_key: str = Field(..., alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # Local-first observability toggle (False = 100% local JSONL traces, zero cloud upload)
    logfire_send: bool = Field(default=False, alias="LOGFIRE_SEND")

    # Adjustable local cache directory for downloaded arXiv PDFs
    arxiv_storage_dir: Path = Field(default=Path("./arxiv_papers"), alias="ARXIV_STORAGE_DIR")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance validated once at startup."""
    return Settings()  # type: ignore[call-arg]
