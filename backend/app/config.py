"""Application configuration management using Pydantic BaseSettings."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # codeinsight-ai/
APP_DIR = Path(__file__).resolve().parent
STORAGE_DIR = APP_DIR / "storage"
KB_STORAGE_DIR = STORAGE_DIR / "knowledge_base"
REPO_STORAGE_DIR = STORAGE_DIR / "repositories"
METADATA_STORAGE_DIR = STORAGE_DIR / "metadata"
FRONTEND_DIR = BASE_DIR / "frontend"


class Settings(BaseSettings):
    """Central configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CodeInsight AI"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"

    # Embeddings & RAG
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    top_k_retrieval: int = Field(default=5, ge=1, le=20)
    max_context_chars: int = Field(default=6000, ge=500, le=32000)
    enable_reranking: bool = True

    # LLM Provider & Model
    llm_provider: str = "local_hf"  # local_hf | hf_inference | openai_compatible
    llm_model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    llm_device: str = "auto"
    llm_max_new_tokens: int = Field(default=768, ge=64, le=4096)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    llm_top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    llm_timeout_seconds: int = Field(default=120, ge=5, le=600)
    auto_load_model_on_startup: bool = False

    # Optional external API inference (never hardcoded)
    hf_api_token: str = ""
    llm_api_base_url: str = ""
    llm_api_key: str = ""

    # GitHub Repository Analyzer
    github_token: str = ""
    max_repo_files: int = Field(default=400, ge=10, le=2000)
    max_file_size_bytes: int = Field(default=262144, ge=1024, le=2097152)
    max_repo_total_bytes: int = Field(default=15728640, ge=102400, le=104857600)
    github_request_timeout: int = Field(default=30, ge=5, le=120)

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]

    def ensure_directories(self) -> None:
        for directory in (
            STORAGE_DIR,
            KB_STORAGE_DIR,
            REPO_STORAGE_DIR,
            METADATA_STORAGE_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
