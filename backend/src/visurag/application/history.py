"""Application service for persisting and retrieving search and grounded-answer history."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID, uuid4

from visurag.database.repository import MetadataRepository
from visurag.domain.errors import NotFoundError
from visurag.domain.models import (
    GroundedAnswerOutput,
    HistoryKind,
    QueryHistoryEntry,
    RetrievalMethod,
    SearchMode,
    SearchOutput,
)

logger = logging.getLogger(__name__)


class HistoryService:
    """Stores and retrieves past search and grounded-answer interactions."""

    def __init__(self, repository: MetadataRepository) -> None:
        self._repo = repository

    def record_search(
        self,
        output: SearchOutput,
        *,
        mode: SearchMode,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
    ) -> QueryHistoryEntry:
        entry = QueryHistoryEntry(
            id=uuid4(),
            query=output.query,
            kind=HistoryKind.SEARCH,
            mode=mode,
            result_limit=limit,
            document_ids=tuple(document_ids or ()),
            status="ok",
            answer=None,
            message=None,
            citations=(),
            evidence=tuple(output.results),
            is_mock_retrieval=output.is_mock,
            retrieval_method=output.retrieval_method,
            provider_name=output.provider_name,
            model_name=output.model_name,
            created_at=datetime.now(UTC),
        )
        return self._repo.create_history_entry(entry)

    def record_answer(
        self,
        output: GroundedAnswerOutput,
        *,
        mode: SearchMode,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
    ) -> QueryHistoryEntry:
        if output.evidence:
            method = output.evidence[0].retrieval_method
        elif mode == SearchMode.TEXT:
            method = RetrievalMethod.TEXT
        elif mode == SearchMode.HYBRID:
            method = (
                RetrievalMethod.HYBRID_MOCK if output.is_mock_retrieval else RetrievalMethod.HYBRID
            )
        else:
            method = (
                RetrievalMethod.VISUAL_MOCK if output.is_mock_retrieval else RetrievalMethod.VISUAL
            )

        entry = QueryHistoryEntry(
            id=uuid4(),
            query=output.query,
            kind=HistoryKind.ANSWER,
            mode=mode,
            result_limit=limit,
            document_ids=tuple(document_ids or ()),
            status=output.status.value,
            answer=output.answer,
            message=output.message,
            citations=tuple(output.citations),
            evidence=tuple(output.evidence),
            is_mock_retrieval=output.is_mock_retrieval,
            retrieval_method=method,
            provider_name=output.answer_provider,
            model_name=output.answer_model,
            created_at=datetime.now(UTC),
        )
        return self._repo.create_history_entry(entry)

    def list_history(self, *, limit: int = 30, offset: int = 0) -> list[QueryHistoryEntry]:
        bounded_limit = max(1, min(limit, 100))
        bounded_offset = max(0, offset)
        return self._repo.list_history(limit=bounded_limit, offset=bounded_offset)

    def get_entry(self, entry_id: UUID) -> QueryHistoryEntry:
        entry = self._repo.get_history_entry(entry_id)
        if entry is None:
            raise NotFoundError(f"History entry '{entry_id}' was not found.")
        return entry

    def delete_entry(self, entry_id: UUID) -> None:
        if not self._repo.delete_history_entry(entry_id):
            raise NotFoundError(f"History entry '{entry_id}' was not found.")

    def clear_history(self) -> int:
        return self._repo.clear_history()
