"""Deterministic mock visual embedding provider for GPU-free tests and local demo mode.

IMPORTANT: This provider is NOT a semantic visual retrieval model. It exists solely for
deterministic testing and local plumbing verification without downloading model weights
or requiring a GPU. All responses produced with this provider are explicitly flagged as
`is_mock=True` and `retrieval_method='visual_mock'`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from visurag.domain.errors import EmbeddingProviderError
from visurag.domain.models import MultiVector


def _unit_vector_from_seed(seed: bytes, dim: int) -> list[float]:
    """Generate a deterministic L2-normalized vector of length `dim` from arbitrary bytes."""
    values: list[float] = []
    counter = 0
    while len(values) < dim:
        digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        for idx in range(0, len(digest), 2):
            if len(values) >= dim:
                break
            raw = int.from_bytes(digest[idx : idx + 2], "big")
            values.append((raw / 32767.5) - 1.0)
        counter += 1

    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class MockVisualEmbeddingProvider:
    """Deterministic mock multivector encoder (clearly labeled as mock/demo mode)."""

    def __init__(
        self,
        *,
        model_name: str = "mock-visual-multivector-v1",
        embedding_dim: int = 16,
        page_token_count: int = 8,
        query_token_count: int = 4,
    ) -> None:
        if embedding_dim < 4:
            raise ValueError("embedding_dim must be >= 4")
        self._model_name = model_name
        self._embedding_dim = embedding_dim
        self._page_token_count = page_token_count
        self._query_token_count = query_token_count

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def is_mock(self) -> bool:
        return True

    def embed_pages(self, page_images: Sequence[bytes]) -> list[MultiVector]:
        if not page_images:
            return []
        results: list[MultiVector] = []
        for img_bytes in page_images:
            if not img_bytes:
                raise EmbeddingProviderError("Cannot embed an empty page image.")
            base_digest = hashlib.sha256(img_bytes).digest()
            tokens = [
                _unit_vector_from_seed(
                    base_digest + f":patch:{token_idx}".encode(),
                    self._embedding_dim,
                )
                for token_idx in range(self._page_token_count)
            ]
            results.append(tokens)
        return results

    def embed_query(self, query: str) -> MultiVector:
        cleaned = query.strip().lower()
        if not cleaned:
            raise EmbeddingProviderError("Cannot embed an empty query.")
        terms = [t for t in cleaned.split() if t]
        tokens: MultiVector = []
        for idx in range(self._query_token_count):
            term = terms[idx % len(terms)]
            tokens.append(
                _unit_vector_from_seed(
                    f"query:{term}:{idx}".encode(),
                    self._embedding_dim,
                )
            )
        return tokens
