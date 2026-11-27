"""Application service for grounded multimodal answers with strict citation validation."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from visurag.answer.interfaces import VisionAnswerProvider
from visurag.application.documents import DocumentService
from visurag.application.search import SearchService
from visurag.domain.models import (
    AnswerEvidencePage,
    AnswerStatus,
    Citation,
    GroundedAnswerOutput,
    RawCitation,
    SearchMode,
    SearchResult,
)


def _validate_citations(
    raw_citations: Sequence[RawCitation],
    allowed_pages: dict[UUID, SearchResult],
) -> tuple[list[Citation], bool]:
    """Validate every citation strictly against the retrieved evidence set.

    Returns (verified_citations, had_invalid_citation).
    """
    verified: list[Citation] = []
    seen_page_ids: set[UUID] = set()
    had_invalid = False

    for raw in raw_citations:
        try:
            parsed_page_id = UUID(raw.page_id)
        except (ValueError, AttributeError):
            had_invalid = True
            continue

        matched = allowed_pages.get(parsed_page_id)
        if matched is None:
            had_invalid = True
            continue

        if raw.page_number is not None and raw.page_number != matched.page_number:
            had_invalid = True
            continue

        if raw.document_id is not None:
            try:
                if UUID(raw.document_id) != matched.document_id:
                    had_invalid = True
                    continue
            except ValueError:
                had_invalid = True
                continue

        if parsed_page_id not in seen_page_ids:
            seen_page_ids.add(parsed_page_id)
            verified.append(
                Citation(
                    document_id=matched.document_id,
                    filename=matched.filename,
                    page_id=matched.page_id,
                    page_number=matched.page_number,
                )
            )

    return verified, had_invalid


class AnswerService:
    """Retrieves visual page evidence, queries VisionAnswerProvider, and validates citations."""

    def __init__(
        self,
        *,
        search_service: SearchService,
        document_service: DocumentService,
        answer_provider: VisionAnswerProvider,
        max_evidence_pages: int = 4,
    ) -> None:
        self._search = search_service
        self._documents = document_service
        self._provider = answer_provider
        self._max_evidence_pages = max(1, max_evidence_pages)

    def answer(
        self,
        *,
        query: str,
        limit: int | None = None,
        document_ids: Sequence[UUID] | None = None,
        mode: SearchMode = SearchMode.VISUAL,
    ) -> GroundedAnswerOutput:
        search_output = self._search.search(
            query=query,
            limit=limit,
            document_ids=document_ids,
            mode=mode,
        )
        evidence = search_output.results

        if not evidence:
            return GroundedAnswerOutput(
                query=search_output.query,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=None,
                message="Insufficient evidence: no indexed document pages matched this question.",
                citations=[],
                evidence=[],
                is_mock_retrieval=search_output.is_mock,
                answer_provider=self._provider.provider_name,
                answer_model=self._provider.model_name,
            )

        if not self._provider.is_configured:
            reason = getattr(
                self._provider,
                "unconfigured_reason",
                "Vision answer provider is not configured.",
            )
            return GroundedAnswerOutput(
                query=search_output.query,
                status=AnswerStatus.PROVIDER_NOT_CONFIGURED,
                answer=None,
                message=str(reason),
                citations=[],
                evidence=evidence,
                is_mock_retrieval=search_output.is_mock,
                answer_provider=self._provider.provider_name,
                answer_model=self._provider.model_name,
            )

        selected_results = evidence[: self._max_evidence_pages]
        evidence_pages: list[AnswerEvidencePage] = []
        allowed_pages: dict[UUID, SearchResult] = {}

        for item in selected_results:
            image_bytes, media_type = self._documents.get_page_image(item.page_id)
            evidence_pages.append(
                AnswerEvidencePage(
                    document_id=item.document_id,
                    filename=item.filename,
                    page_id=item.page_id,
                    page_number=item.page_number,
                    image_bytes=image_bytes,
                    mime_type=media_type,
                )
            )
            allowed_pages[item.page_id] = item

        raw_output = self._provider.generate_answer(
            query=search_output.query,
            evidence_pages=evidence_pages,
        )

        if not raw_output.sufficient_evidence or not raw_output.answer:
            return GroundedAnswerOutput(
                query=search_output.query,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=None,
                message=(
                    raw_output.reason
                    or "Insufficient evidence: the retrieved pages do not support an answer."
                ),
                citations=[],
                evidence=evidence,
                is_mock_retrieval=search_output.is_mock,
                answer_provider=self._provider.provider_name,
                answer_model=self._provider.model_name,
            )

        verified_citations, had_invalid = _validate_citations(
            raw_output.citations,
            allowed_pages,
        )
        if had_invalid or not verified_citations:
            return GroundedAnswerOutput(
                query=search_output.query,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=None,
                message=(
                    "Insufficient evidence: model response could not be verified against "
                    "the retrieved pages (missing or invalid citation)."
                ),
                citations=[],
                evidence=evidence,
                is_mock_retrieval=search_output.is_mock,
                answer_provider=self._provider.provider_name,
                answer_model=self._provider.model_name,
            )

        return GroundedAnswerOutput(
            query=search_output.query,
            status=AnswerStatus.ANSWERED,
            answer=raw_output.answer,
            message=None,
            citations=verified_citations,
            evidence=evidence,
            is_mock_retrieval=search_output.is_mock,
            answer_provider=self._provider.provider_name,
            answer_model=self._provider.model_name,
        )
