"""REST endpoint for visual page retrieval (/api/v1/search)."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from visurag.application.history import HistoryService
from visurag.application.search import SearchService
from visurag.domain.models import RetrievalMethod, SearchMode

router = APIRouter(prefix="/api/v1", tags=["search"])


class SearchRequest(BaseModel):
    query: str
    limit: int | None = None
    document_ids: list[UUID] = Field(default_factory=list)
    mode: SearchMode = SearchMode.VISUAL


class SearchResultResponse(BaseModel):
    document_id: UUID
    filename: str
    page_id: UUID
    page_number: int
    score: float
    image_url: str
    matched_text: str | None = None
    retrieval_method: RetrievalMethod


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultResponse]
    retrieval_method: RetrievalMethod
    is_mock: bool
    embedding_provider: str
    embedding_model: str
    score_note: str = "Ranking scores are model- and index-specific, not calibrated probabilities."


@router.post("/search", response_model=SearchResponse)
def search_documents(request: Request, body: SearchRequest) -> SearchResponse:
    """Visually retrieve ranked PDF pages matching a natural-language query."""
    service: SearchService = request.app.state.search_service
    output = service.search(
        query=body.query,
        limit=body.limit,
        document_ids=body.document_ids or None,
        mode=body.mode,
    )
    history_service: HistoryService | None = getattr(request.app.state, "history_service", None)
    if history_service is not None:
        resolved_limit = body.limit or request.app.state.settings.default_search_limit
        history_service.record_search(
            output,
            mode=body.mode,
            limit=resolved_limit,
            document_ids=body.document_ids or None,
        )
    return SearchResponse(
        query=output.query,
        results=[
            SearchResultResponse(
                document_id=item.document_id,
                filename=item.filename,
                page_id=item.page_id,
                page_number=item.page_number,
                score=item.score,
                image_url=f"/api/v1/pages/{item.page_id}/image",
                matched_text=item.matched_text,
                retrieval_method=item.retrieval_method,
            )
            for item in output.results
        ],
        retrieval_method=output.retrieval_method,
        is_mock=output.is_mock,
        embedding_provider=output.provider_name,
        embedding_model=output.model_name,
    )
