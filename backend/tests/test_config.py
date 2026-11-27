"""Tests for typed configuration validation and secret safety."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from visurag.config import Settings


def test_default_settings_are_valid() -> None:
    settings = Settings(_env_file=None)
    assert settings.env == "development"
    assert settings.api_port == 8000
    assert settings.max_upload_size_bytes == 50 * 1024 * 1024
    assert settings.default_search_limit <= settings.max_search_limit
    assert settings.cors_origin_list == ["http://localhost:5173", "http://localhost:3000"]


def test_empty_secret_strings_normalize_to_none() -> None:
    settings = Settings(
        _env_file=None,
        qdrant_api_key="   ",
        embedding_api_key=" ",
        answer_api_key="",
    )
    assert settings.qdrant_api_key is None
    assert settings.embedding_api_key is None
    assert settings.answer_api_key is None


def test_public_summary_excludes_secrets_and_internal_paths() -> None:
    settings = Settings(
        _env_file=None,
        qdrant_api_key="super-secret-qdrant-key",
        embedding_api_key="super-secret-jina-key",
        answer_api_key="super-secret-answer-key",
        database_url="postgresql://user:super-secret-db-pass@db:5432/visurag",
    )
    summary = settings.public_summary()
    serialized = str(summary)
    assert "super-secret-qdrant-key" not in serialized
    assert "super-secret-jina-key" not in serialized
    assert "super-secret-answer-key" not in serialized
    assert "super-secret-db-pass" not in serialized
    assert "storage_root" not in summary
    assert "database_url" not in summary


@pytest.mark.parametrize(
    ("kwargs", "expected_field"),
    [
        ({"database_url": "sqlite:///local.db"}, "database_url"),
        ({"redis_url": "http://localhost:6379"}, "redis_url"),
        ({"qdrant_url": "ftp://localhost:6333"}, "qdrant_url"),
        ({"embedding_device": "tpu"}, "embedding_device"),
        ({"max_upload_size_mb": 0}, "max_upload_size_mb"),
        ({"max_pages_per_document": 0}, "max_pages_per_document"),
        ({"default_search_limit": 25, "max_search_limit": 10}, "default_search_limit"),
        ({"dependency_check_timeout_seconds": 0}, "dependency_check_timeout_seconds"),
    ],
)
def test_invalid_settings_rejected(kwargs: dict[str, object], expected_field: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, **kwargs)
    assert expected_field in str(exc_info.value)
