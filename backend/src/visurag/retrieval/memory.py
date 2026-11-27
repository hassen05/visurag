"""In-memory multivector store using exact MaxSim cosine scoring for tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from threading import RLock
from uuid import UUID

from visurag.domain.errors import VectorStoreError
from visurag.domain.models import MultiVector, PageVectorRecord, VectorMatch


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def max_sim_score(query_vectors: MultiVector, page_vectors: MultiVector) -> float:
    """Compute late-interaction MaxSim score: sum_i max_j cos(q_i, p_j)."""
    if not query_vectors or not page_vectors:
        return 0.0
    total = 0.0
    for q_vec in query_vectors:
        best = max(_cosine(q_vec, p_vec) for p_vec in page_vectors)
        total += best
    return total


class InMemoryVectorStore:
    """Thread-safe in-memory multivector index mirroring Qdrant MaxSim behavior."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._vector_dim: int | None = None
        self._records: dict[UUID, PageVectorRecord] = {}

    def ensure_collection(self, vector_dim: int) -> None:
        if vector_dim < 1:
            raise VectorStoreError("Vector dimension must be positive.")
        with self._lock:
            if self._vector_dim is None:
                self._vector_dim = vector_dim

    def upsert_page_vectors(self, records: Sequence[PageVectorRecord]) -> None:
        with self._lock:
            for record in records:
                if not record.vectors:
                    raise VectorStoreError("Cannot upsert empty multivector.")
                if self._vector_dim is not None:
                    for vec in record.vectors:
                        if len(vec) != self._vector_dim:
                            raise VectorStoreError(
                                f"Expected vector dim {self._vector_dim}, got {len(vec)}."
                            )
                self._records[record.page_id] = record

    def search(
        self,
        query_vectors: MultiVector,
        *,
        limit: int = 5,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[VectorMatch]:
        if not query_vectors:
            return []
        doc_filter = set(document_ids) if document_ids else None

        with self._lock:
            candidates = list(self._records.values())

        matches: list[VectorMatch] = []
        for record in candidates:
            if doc_filter is not None and record.document_id not in doc_filter:
                continue
            score = max_sim_score(query_vectors, record.vectors)
            matches.append(
                VectorMatch(
                    page_id=record.page_id,
                    document_id=record.document_id,
                    page_number=record.page_number,
                    score=score,
                )
            )

        matches.sort(key=lambda m: (-m.score, str(m.document_id), m.page_number, str(m.page_id)))
        return matches[:limit]

    def delete_document_vectors(self, document_id: UUID) -> None:
        with self._lock:
            to_remove = [
                page_id
                for page_id, record in self._records.items()
                if record.document_id == document_id
            ]
            for page_id in to_remove:
                self._records.pop(page_id, None)
