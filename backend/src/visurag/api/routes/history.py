"""REST endpoints for persisted search and grounded-answer history (/api/v1/history)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response, status
from pydantic import BaseModel, Field

from visurag.api.routes.answer import CitationResponse
from visurag.api.routes.search import SearchResultResponse
from visurag.application.history import HistoryService
from visurag.domain.models import HistoryKind, QueryHistoryEntry, RetrievalMethod, SearchMode

router = APIRouter(prefix="/api/v1", tags=["history"])


class HistoryEntryResponse(BaseModel):
    id: UUID
    query: str
    kind: HistoryKind
    mode: SearchMode
    limit: int
    document_ids: list[UUID] = Field(default_factory=list)
    status: str
    answer: str | None = None
    message: str | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    evidence: list[SearchResultResponse] = Field(default_factory=list)
    is_mock_retrieval: bool
    retrieval_method: RetrievalMethod
    provider_name: str | None = None
    model_name: str | None = None
    created_at: datetime

    @classmethod
    def from_domain(cls, entry: QueryHistoryEntry) -> HistoryEntryResponse:
        return cls(
            id=entry.id,
            query=entry.query,
            kind=entry.kind,
            mode=entry.mode,
            limit=entry.result_limit,
            document_ids=list(entry.document_ids),
            status=entry.status,
            answer=entry.answer,
            message=entry.message,
            citations=[
                CitationResponse(
                    document_id=c.document_id,
                    filename=c.filename,
                    page_id=c.page_id,
                    page_number=c.page_number,
                )
                for c in entry.citations
            ],
            evidence=[
                SearchResultResponse(
                    document_id=e.document_id,
                    filename=e.filename,
                    page_id=e.page_id,
                    page_number=e.page_number,
                    score=e.score,
                    image_url=f"/api/v1/pages/{e.page_id}/image",
                    matched_text=e.matched_text,
                    retrieval_method=e.retrieval_method,
                )
                for e in entry.evidence
            ],
            is_mock_retrieval=entry.is_mock_retrieval,
            retrieval_method=entry.retrieval_method,
            provider_name=entry.provider_name,
            model_name=entry.model_name,
            created_at=entry.created_at,
        )


class HistoryListResponse(BaseModel):
    entries: list[HistoryEntryResponse]
    count: int


class HistoryClearResponse(BaseModel):
    deleted: int


def _get_history_service(request: Request) -> HistoryService:
    return request.app.state.history_service


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HistoryListResponse:
    """List recent saved search and grounded-answer entries (newest first)."""
    service = _get_history_service(request)
    entries = service.list_history(limit=limit, offset=offset)
    return HistoryListResponse(
        entries=[HistoryEntryResponse.from_domain(item) for item in entries],
        count=len(entries),
    )


@router.get("/history/{entry_id}", response_model=HistoryEntryResponse)
def get_history_entry(request: Request, entry_id: UUID) -> HistoryEntryResponse:
    """Retrieve a single saved history entry."""
    service = _get_history_service(request)
    return HistoryEntryResponse.from_domain(service.get_entry(entry_id))


@router.delete("/history/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_history_entry(request: Request, entry_id: UUID) -> Response:
    """Delete a single saved history entry."""
    service = _get_history_service(request)
    service.delete_entry(entry_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/history", response_model=HistoryClearResponse)
def clear_history(request: Request) -> HistoryClearResponse:
    """Clear all saved search and answer history entries."""
    service = _get_history_service(request)
    deleted = service.clear_history()
    return HistoryClearResponse(deleted=deleted)
