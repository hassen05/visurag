"""Typed environment configuration and validation for VisuRAG."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="VISURAG_",
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # Infrastructure connections
    database_url: str = "postgresql://visurag:change_me_postgres_password@localhost:5432/visurag"
    redis_url: str = "redis://localhost:6379/0"
    rq_queue_name: str = Field(default="visurag_ingestion", min_length=1, max_length=64)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = Field(default="visurag_pages", min_length=1, max_length=128)

    # Local filesystem storage (internal only; never expose in API responses)
    storage_root: Path = Path("./data/storage")

    # Bounded limits & timeouts
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)
    max_pages_per_document: int = Field(default=200, ge=1, le=2000)
    pdf_render_dpi: int = Field(default=150, ge=72, le=300)
    default_search_limit: int = Field(default=5, ge=1, le=100)
    max_search_limit: int = Field(default=20, ge=1, le=100)
    max_answer_evidence_pages: int = Field(default=4, ge=1, le=10)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    dependency_check_timeout_seconds: float = Field(default=3.0, gt=0.0, le=30.0)

    # Visual embedding provider
    embedding_provider: Literal["mock", "colpali", "colqwen", "jina"] = "mock"
    embedding_model: str = Field(default="vidore/colqwen2-v1.0", min_length=1)
    embedding_api_key: SecretStr | None = None
    embedding_base_url: str = "https://api.jina.ai/v1/embeddings"
    embedding_device: Literal["cpu", "cuda"] = "cpu"
    embedding_batch_size: int = Field(default=4, ge=1, le=128)

    # Vision answer provider
    answer_provider: Literal["none", "mock", "gemini", "anthropic", "openai"] = "none"
    answer_model: str = ""
    answer_api_key: SecretStr | None = None

    # MCP
    mcp_enabled: bool = True

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        if not value.startswith(("postgresql://", "postgresql+psycopg://")):
            raise ValueError(
                "database_url must start with 'postgresql://' or 'postgresql+psycopg://'"
            )
        return value

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: str) -> str:
        if not value.startswith(("redis://", "rediss://")):
            raise ValueError("redis_url must start with 'redis://' or 'rediss://'")
        return value

    @field_validator("qdrant_url", "embedding_base_url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("URL must start with 'http://' or 'https://'")
        return value.rstrip("/")

    @field_validator("qdrant_api_key", "embedding_api_key", "answer_api_key", mode="before")
    @classmethod
    def empty_secret_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def validate_search_bounds(self) -> Settings:
        if self.default_search_limit > self.max_search_limit:
            raise ValueError("default_search_limit must be less than or equal to max_search_limit")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def public_summary(self) -> dict[str, Any]:
        """Return safe, non-secret configuration metadata suitable for UI/diagnostics."""
        return {
            "env": self.env,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_device": self.embedding_device,
            "answer_provider": self.answer_provider,
            "answer_model": self.answer_model or None,
            "mcp_enabled": self.mcp_enabled,
            "max_upload_size_mb": self.max_upload_size_mb,
            "max_pages_per_document": self.max_pages_per_document,
            "default_search_limit": self.default_search_limit,
            "max_search_limit": self.max_search_limit,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
