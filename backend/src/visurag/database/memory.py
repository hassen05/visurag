"""In-memory MetadataRepository implementation for deterministic unit/integration tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from threading import RLock
from uuid import UUID

from visurag.domain.errors import ConflictError, NotFoundError
from visurag.domain.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    JobStatus,
    Page,
    QueryHistoryEntry,
)


class InMemoryMetadataRepository:
    """Thread-safe in-memory metadata store mirroring PostgreSQL constraints for tests."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._documents: dict[UUID, Document] = {}
        self._sha_index: dict[str, UUID] = {}
        self._pages: dict[UUID, Page] = {}
        self._page_num_index: dict[tuple[UUID, int], UUID] = {}
        self._jobs: dict[UUID, IngestionJob] = {}
        self._history: dict[UUID, QueryHistoryEntry] = {}

    def ensure_schema(self) -> None:
        return None

    def create_document(self, document: Document) -> Document:
        with self._lock:
            if document.content_sha256 in self._sha_index:
                raise ConflictError("A document with identical content already exists.")
            self._documents[document.id] = document
            self._sha_index[document.content_sha256] = document.id
            return document

    def get_document(self, document_id: UUID) -> Document | None:
        with self._lock:
            return self._documents.get(document_id)

    def get_document_by_sha256(self, content_sha256: str) -> Document | None:
        with self._lock:
            doc_id = self._sha_index.get(content_sha256)
            return self._documents.get(doc_id) if doc_id is not None else None

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Document]:
        with self._lock:
            docs = list(self._documents.values())
            if status is not None:
                docs = [doc for doc in docs if doc.status == status]
            docs.sort(key=lambda d: d.created_at, reverse=True)
            return docs[offset : offset + limit]

    def update_document_status(
        self,
        document_id: UUID,
        status: DocumentStatus,
        *,
        page_count: int | None = None,
        error_message: str | None = None,
        updated_at: datetime | None = None,
    ) -> Document:
        with self._lock:
            existing = self._documents.get(document_id)
            if existing is None:
                raise NotFoundError(f"Document '{document_id}' was not found.")
            updated = replace(
                existing,
                status=status,
                page_count=page_count if page_count is not None else existing.page_count,
                error_message=error_message,
                updated_at=updated_at or datetime.now(UTC),
            )
            self._documents[document_id] = updated
            return updated

    def delete_document(self, document_id: UUID) -> bool:
        with self._lock:
            existing = self._documents.pop(document_id, None)
            if existing is None:
                return False
            self._sha_index.pop(existing.content_sha256, None)

            page_ids = [pid for pid, page in self._pages.items() if page.document_id == document_id]
            for pid in page_ids:
                page = self._pages.pop(pid)
                self._page_num_index.pop((page.document_id, page.page_number), None)

            job_ids = [jid for jid, job in self._jobs.items() if job.document_id == document_id]
            for jid in job_ids:
                self._jobs.pop(jid)
            return True

    def upsert_page(self, page: Page) -> Page:
        with self._lock:
            if page.document_id not in self._documents:
                raise NotFoundError(f"Document '{page.document_id}' was not found.")
            key = (page.document_id, page.page_number)
            existing_id = self._page_num_index.get(key)
            if existing_id is not None:
                existing = self._pages[existing_id]
                updated = replace(
                    existing,
                    image_path=page.image_path,
                    width=page.width,
                    height=page.height,
                    visual_index_status=page.visual_index_status,
                    text_content=page.text_content,
                )
                self._pages[existing_id] = updated
                return updated
            self._pages[page.id] = page
            self._page_num_index[key] = page.id
            return page

    def get_page(self, page_id: UUID) -> Page | None:
        with self._lock:
            return self._pages.get(page_id)

    def get_page_by_number(self, document_id: UUID, page_number: int) -> Page | None:
        with self._lock:
            page_id = self._page_num_index.get((document_id, page_number))
            return self._pages.get(page_id) if page_id is not None else None

    def list_pages(self, document_id: UUID) -> list[Page]:
        with self._lock:
            pages = [p for p in self._pages.values() if p.document_id == document_id]
            pages.sort(key=lambda p: p.page_number)
            return pages

    def list_ready_pages(
        self,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[tuple[Document, Page]]:
        doc_filter = set(document_ids) if document_ids else None
        with self._lock:
            pairs: list[tuple[Document, Page]] = []
            for page in self._pages.values():
                doc = self._documents.get(page.document_id)
                if doc is None or doc.status != DocumentStatus.READY:
                    continue
                if doc_filter is not None and doc.id not in doc_filter:
                    continue
                pairs.append((doc, page))
            pairs.sort(key=lambda item: (str(item[0].id), item[1].page_number))
            return pairs

    def create_job(self, job: IngestionJob) -> IngestionJob:
        with self._lock:
            if job.document_id not in self._documents:
                raise NotFoundError(f"Document '{job.document_id}' was not found.")
            self._jobs[job.id] = job
            return job

    def get_job(self, job_id: UUID) -> IngestionJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_latest_job_for_document(self, document_id: UUID) -> IngestionJob | None:
        with self._lock:
            jobs = [j for j in self._jobs.values() if j.document_id == document_id]
            if not jobs:
                return None
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs[0]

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
    ) -> IngestionJob:
        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is None:
                raise NotFoundError(f"Ingestion job '{job_id}' was not found.")
            updated = replace(
                existing,
                status=status if status is not None else existing.status,
                progress_current=(
                    progress_current if progress_current is not None else existing.progress_current
                ),
                progress_total=(
                    progress_total if progress_total is not None else existing.progress_total
                ),
                error_message=(
                    None
                    if clear_error
                    else (error_message if error_message is not None else existing.error_message)
                ),
                started_at=started_at if started_at is not None else existing.started_at,
                finished_at=finished_at if finished_at is not None else existing.finished_at,
                updated_at=updated_at or datetime.now(UTC),
            )
            self._jobs[job_id] = updated
            return updated

    def create_history_entry(self, entry: QueryHistoryEntry) -> QueryHistoryEntry:
        with self._lock:
            self._history[entry.id] = entry
            return entry

    def list_history(self, *, limit: int = 30, offset: int = 0) -> list[QueryHistoryEntry]:
        with self._lock:
            entries = list(self._history.values())
            entries.sort(key=lambda e: e.created_at, reverse=True)
            return entries[offset : offset + limit]

    def get_history_entry(self, entry_id: UUID) -> QueryHistoryEntry | None:
        with self._lock:
            return self._history.get(entry_id)

    def delete_history_entry(self, entry_id: UUID) -> bool:
        with self._lock:
            return self._history.pop(entry_id, None) is not None

    def clear_history(self) -> int:
        with self._lock:
            count = len(self._history)
            self._history.clear()
            return count
