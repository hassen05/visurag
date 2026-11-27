"""Pure vector store interfaces (zero Qdrant/vendor imports)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

from visurag.domain.models import MultiVector, PageVectorRecord, VectorMatch


class VectorIndexDeleter(Protocol):
    """Deletes all indexed page vectors associated with a document."""

    def delete_document_vectors(self, document_id: UUID) -> None: ...


class VectorStore(VectorIndexDeleter, Protocol):
    """Multivector index interface for storing and searching page embeddings."""

    def ensure_collection(self, vector_dim: int) -> None:
        """Create the multivector collection idempotently if it does not exist."""
        ...

    def upsert_page_vectors(self, records: Sequence[PageVectorRecord]) -> None:
        """Upsert page-level multivectors with minimal ID/page metadata payloads."""
        ...

    def search(
        self,
        query_vectors: MultiVector,
        *,
        limit: int = 5,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[VectorMatch]:
        """Search indexed pages by multivector late-interaction similarity."""
        ...


class NoopVectorIndexDeleter:
    """No-op deleter useful in isolated storage/metadata-only unit tests."""

    def delete_document_vectors(self, document_id: UUID) -> None:
        return None
