"""Pure interface for replaceable visual document embedding providers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from visurag.domain.models import MultiVector


class VisualEmbeddingProvider(Protocol):
    """Encodes rendered PDF page images and text queries into late-interaction multivectors."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def is_mock(self) -> bool:
        """True only for deterministic test/demo providers, never for real visual models."""
        ...

    def embed_pages(self, page_images: Sequence[bytes]) -> list[MultiVector]:
        """Encode a batch of rendered page PNG images into per-page multivectors."""
        ...

    def embed_query(self, query: str) -> MultiVector:
        """Encode a search query string into a multivector."""
        ...
