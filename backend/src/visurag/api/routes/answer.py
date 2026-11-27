"""Grounded multimodal answer endpoint (/api/v1/answer)."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from visurag.api.routes.search import SearchResultResponse
from visurag.application.answer import AnswerService
from visurag.application.history import HistoryService
from visurag.domain.models import AnswerStatus, SearchMode

router = APIRouter(prefix="/api/v1", tags=["answer"])


class AnswerRequest(BaseModel):
    query: str
    limit: int | None = None
    document_ids: list[UUID] = Field(default_factory=list)
    mode: SearchMode = SearchMode.VISUAL


class CitationResponse(BaseModel):
    document_id: UUID
    filename: str
    page_id: UUID
    page_number: int


class AnswerResponse(BaseModel):
    query: str
    status: AnswerStatus
    answer: str | None = None
    message: str | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    evidence: list[SearchResultResponse] = Field(default_factory=list)
    is_mock_retrieval: bool
    answer_provider: str
    answer_model: str | None = None


@router.post("/answer", response_model=AnswerResponse)
def answer_question(request: Request, body: AnswerRequest) -> AnswerResponse:
    """Retrieve relevant page evidence and generate a grounded answer with verified citations."""
    answer_service: AnswerService = request.app.state.answer_service
    output = answer_service.answer(
        query=body.query,
        limit=body.limit,
        document_ids=body.document_ids or None,
        mode=body.mode,
    )
    history_service: HistoryService | None = getattr(request.app.state, "history_service", None)
    if history_service is not None:
        resolved_limit = body.limit or request.app.state.settings.default_search_limit
        history_service.record_answer(
            output,
            mode=body.mode,
            limit=resolved_limit,
            document_ids=body.document_ids or None,
        )
    return AnswerResponse(
        query=output.query,
        status=output.status,
        answer=output.answer,
        message=output.message,
        citations=[
            CitationResponse(
                document_id=cit.document_id,
                filename=cit.filename,
                page_id=cit.page_id,
                page_number=cit.page_number,
            )
            for cit in output.citations
        ],
        evidence=[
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
            for item in output.evidence
        ],
        is_mock_retrieval=output.is_mock_retrieval,
        answer_provider=output.answer_provider,
        answer_model=output.answer_model,
    )
