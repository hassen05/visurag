"""Visual embedding provider interfaces and adapters (cloud, local, and mock)."""

from visurag.embeddings.colqwen import ColQwenEmbeddingProvider
from visurag.embeddings.factory import create_embedding_provider
from visurag.embeddings.interfaces import VisualEmbeddingProvider
from visurag.embeddings.jina import JinaVisualEmbeddingProvider
from visurag.embeddings.mock import MockVisualEmbeddingProvider

__all__ = [
    "ColQwenEmbeddingProvider",
    "JinaVisualEmbeddingProvider",
    "MockVisualEmbeddingProvider",
    "VisualEmbeddingProvider",
    "create_embedding_provider",
]
