"""Factory for selecting the configured visual embedding provider."""

from __future__ import annotations

from visurag.config import Settings
from visurag.domain.errors import EmbeddingProviderError
from visurag.embeddings.colqwen import ColQwenEmbeddingProvider
from visurag.embeddings.interfaces import VisualEmbeddingProvider
from visurag.embeddings.jina import JinaVisualEmbeddingProvider
from visurag.embeddings.mock import MockVisualEmbeddingProvider


def create_embedding_provider(settings: Settings) -> VisualEmbeddingProvider:
    """Instantiate the configured VisualEmbeddingProvider adapter (cloud, local, or mock)."""
    provider = settings.embedding_provider
    if provider == "mock":
        return MockVisualEmbeddingProvider()
    if provider == "jina":
        api_key = (
            settings.embedding_api_key.get_secret_value()
            if settings.embedding_api_key is not None
            else None
        )
        return JinaVisualEmbeddingProvider(
            api_key=api_key,
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            timeout_seconds=settings.request_timeout_seconds,
            base_url=settings.embedding_base_url,
        )
    if provider in {"colqwen", "colpali"}:
        return ColQwenEmbeddingProvider(
            provider_name=provider,
            model_name=settings.embedding_model,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
        )
    raise EmbeddingProviderError(f"Unsupported embedding provider: '{provider}'.")
