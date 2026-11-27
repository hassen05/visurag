"""Application service for visual, text, and hybrid page retrieval (shared by REST and MCP)."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from visurag.database.repository import MetadataRepository
from visurag.domain.errors import ValidationError
from visurag.domain.models import (
    DocumentStatus,
    RetrievalMethod,
    SearchMode,
    SearchOutput,
    SearchResult,
)
from visurag.embeddings.interfaces import VisualEmbeddingProvider
from visurag.retrieval.interface import VectorStore
from visurag.retrieval.text import rank_pages_bm25, reciprocal_rank_fusion


class SearchService:
    """Supports visual-only, text-only (BM25), and hybrid (RRF) page retrieval."""

    def __init__(
        self,
        *,
        repository: MetadataRepository,
        embedding_provider: VisualEmbeddingProvider,
        vector_store: VectorStore,
        default_limit: int = 5,
        max_limit: int = 20,
    ) -> None:
        self._repo = repository
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._default_limit = default_limit
        self._max_limit = max_limit

    def _search_visual(
        self,
        clean_query: str,
        *,
        limit: int,
        document_ids: Sequence[UUID] | None,
    ) -> list[SearchResult]:
        query_vectors = self._embedding_provider.embed_query(clean_query)
        fetch_limit = min(self._max_limit * 2, max(limit, limit + 5))
        doc_filter = list(document_ids) if document_ids else None
        raw_matches = self._vector_store.search(
            query_vectors,
            limit=fetch_limit,
            document_ids=doc_filter,
        )

        method = (
            RetrievalMethod.VISUAL_MOCK
            if self._embedding_provider.is_mock
            else RetrievalMethod.VISUAL
        )

        results: list[SearchResult] = []
        seen_pages: set[UUID] = set()
        for match in raw_matches:
            if match.page_id in seen_pages:
                continue
            document = self._repo.get_document(match.document_id)
            if document is None or document.status != DocumentStatus.READY:
                continue
            page = self._repo.get_page(match.page_id)
            if page is None:
                continue
            seen_pages.add(page.id)
            results.append(
                SearchResult(
                    document_id=document.id,
                    filename=document.filename,
                    page_id=page.id,
                    page_number=page.page_number,
                    score=match.score,
                    retrieval_method=method,
                    matched_text=None,
                )
            )
            if len(results) >= limit:
                break
        return results

    def _search_text(
        self,
        clean_query: str,
        *,
        limit: int,
        document_ids: Sequence[UUID] | None,
    ) -> list[SearchResult]:
        ready_pages = self._repo.list_ready_pages(document_ids=document_ids)
        return rank_pages_bm25(clean_query, ready_pages, limit=limit)

    def search(
        self,
        *,
        query: str,
        limit: int | None = None,
        document_ids: Sequence[UUID] | None = None,
        mode: SearchMode = SearchMode.VISUAL,
    ) -> SearchOutput:
        clean_query = query.strip()
        if not clean_query:
            raise ValidationError("Search query must not be empty.")

        resolved_limit = self._default_limit if limit is None else limit
        if resolved_limit < 1 or resolved_limit > self._max_limit:
            raise ValidationError(f"Search limit must be between 1 and {self._max_limit}.")

        if mode == SearchMode.TEXT:
            text_results = self._search_text(
                clean_query,
                limit=resolved_limit,
                document_ids=document_ids,
            )
            return SearchOutput(
                query=clean_query,
                results=text_results,
                retrieval_method=RetrievalMethod.TEXT,
                is_mock=False,
                provider_name="bm25-text",
                model_name="pymupdf-text-bm25",
            )

        if mode == SearchMode.HYBRID:
            pool_limit = min(self._max_limit, max(resolved_limit, resolved_limit * 2))
            visual_results = self._search_visual(
                clean_query,
                limit=pool_limit,
                document_ids=document_ids,
            )
            text_results = self._search_text(
                clean_query,
                limit=pool_limit,
                document_ids=document_ids,
            )
            method = (
                RetrievalMethod.HYBRID_MOCK
                if self._embedding_provider.is_mock
                else RetrievalMethod.HYBRID
            )
            fused = reciprocal_rank_fusion(
                visual_results,
                text_results,
                retrieval_method=method,
                limit=resolved_limit,
            )
            return SearchOutput(
                query=clean_query,
                results=fused,
                retrieval_method=method,
                is_mock=self._embedding_provider.is_mock,
                provider_name=f"{self._embedding_provider.provider_name}+bm25",
                model_name=self._embedding_provider.model_name,
            )

        visual_results = self._search_visual(
            clean_query,
            limit=resolved_limit,
            document_ids=document_ids,
        )
        method = (
            RetrievalMethod.VISUAL_MOCK
            if self._embedding_provider.is_mock
            else RetrievalMethod.VISUAL
        )
        return SearchOutput(
            query=clean_query,
            results=visual_results,
            retrieval_method=method,
            is_mock=self._embedding_provider.is_mock,
            provider_name=self._embedding_provider.provider_name,
            model_name=self._embedding_provider.model_name,
        )
