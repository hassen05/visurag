"""Metadata repository protocol for documents, pages, and ingestion jobs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol
from uuid import UUID

from visurag.domain.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    JobStatus,
    Page,
    QueryHistoryEntry,
)


class MetadataRepository(Protocol):
    """Persistence contract for document, page, and ingestion job metadata."""

    def ensure_schema(self) -> None:
        """Create required tables/indexes idempotently."""
        ...

    def create_document(self, document: Document) -> Document: ...

    def get_document(self, document_id: UUID) -> Document | None: ...

    def get_document_by_sha256(self, content_sha256: str) -> Document | None: ...

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Document]: ...

    def update_document_status(
        self,
        document_id: UUID,
        status: DocumentStatus,
        *,
        page_count: int | None = None,
        error_message: str | None = None,
        updated_at: datetime | None = None,
    ) -> Document: ...

    def delete_document(self, document_id: UUID) -> bool: ...

    def upsert_page(self, page: Page) -> Page: ...

    def get_page(self, page_id: UUID) -> Page | None: ...

    def get_page_by_number(self, document_id: UUID, page_number: int) -> Page | None: ...

    def list_pages(self, document_id: UUID) -> list[Page]: ...

    def list_ready_pages(
        self,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[tuple[Document, Page]]: ...

    def create_job(self, job: IngestionJob) -> IngestionJob: ...

    def get_job(self, job_id: UUID) -> IngestionJob | None: ...

    def get_latest_job_for_document(self, document_id: UUID) -> IngestionJob | None: ...

    def update_job(
        self,
        job_id: UUID,
        *,
        status: JobStatus | None = None,
        progress_current: int | None = None,
        progress_total: int | None = None,
        error_message: str | None = None,
        clear_error: bool = False,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        updated_at: datetime | None = None,
    ) -> IngestionJob: ...

    def create_history_entry(self, entry: QueryHistoryEntry) -> QueryHistoryEntry: ...

    def list_history(self, *, limit: int = 30, offset: int = 0) -> list[QueryHistoryEntry]: ...

    def get_history_entry(self, entry_id: UUID) -> QueryHistoryEntry | None: ...

    def delete_history_entry(self, entry_id: UUID) -> bool: ...

    def clear_history(self) -> int: ...
