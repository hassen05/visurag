"""Application services for PDF upload, async ingestion, retry, deletion, and page access."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import UUID, uuid4

from visurag.database.repository import MetadataRepository
from visurag.domain.errors import (
    ConflictError,
    EmbeddingProviderError,
    NotFoundError,
    PdfRenderError,
    StorageError,
    ValidationError,
    VectorStoreError,
    VisuRAGError,
)
from visurag.domain.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    JobStatus,
    Page,
    PageVectorRecord,
    VisualIndexStatus,
)
from visurag.domain.validation import validate_pdf_upload
from visurag.embeddings.interfaces import VisualEmbeddingProvider
from visurag.ingestion.interfaces import JobQueue, PdfRenderer
from visurag.retrieval.interface import NoopVectorIndexDeleter, VectorIndexDeleter, VectorStore
from visurag.storage.interface import (
    ObjectStorage,
    document_prefix,
    page_image_key,
    source_pdf_key,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UploadResult:
    document: Document
    job: IngestionJob
    deduplicated: bool


@dataclass(frozen=True)
class DocumentDetail:
    document: Document
    latest_job: IngestionJob | None
    pages: list[Page]


class IngestionService:
    """Executes asynchronous PDF rendering, batch visual embedding, and vector indexing."""

    def __init__(
        self,
        *,
        repository: MetadataRepository,
        storage: ObjectStorage,
        renderer: PdfRenderer,
        embedding_provider: VisualEmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        render_dpi: int = 150,
        max_pages_per_document: int = 200,
        embedding_batch_size: int = 4,
    ) -> None:
        self._repo = repository
        self._storage = storage
        self._renderer = renderer
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._render_dpi = render_dpi
        self._max_pages_per_document = max_pages_per_document
        self._embedding_batch_size = max(1, embedding_batch_size)

    def _index_page_batch(
        self,
        batch: list[tuple[Page, bytes]],
        collection_initialized: bool,
    ) -> bool:
        """Batch-embed rendered pages and upsert multivectors into the vector store."""
        if not batch or self._embedding_provider is None or self._vector_store is None:
            return collection_initialized

        images = [img_bytes for _, img_bytes in batch]
        try:
            vectors_list = self._embedding_provider.embed_pages(images)
            if len(vectors_list) != len(batch):
                raise EmbeddingProviderError(
                    "Visual embedding provider returned a mismatched batch length."
                )
            if not vectors_list or not vectors_list[0]:
                raise EmbeddingProviderError("Visual embedding provider returned empty vectors.")

            vector_dim = len(vectors_list[0][0])
            if not collection_initialized:
                self._vector_store.ensure_collection(vector_dim)
                collection_initialized = True

            records = [
                PageVectorRecord(
                    page_id=page.id,
                    document_id=page.document_id,
                    page_number=page.page_number,
                    vectors=vectors,
                )
                for (page, _), vectors in zip(batch, vectors_list, strict=True)
            ]
            self._vector_store.upsert_page_vectors(records)

            for page, _ in batch:
                self._repo.upsert_page(replace(page, visual_index_status=VisualIndexStatus.INDEXED))
            return collection_initialized
        except Exception:
            for page, _ in batch:
                self._repo.upsert_page(replace(page, visual_index_status=VisualIndexStatus.FAILED))
            raise

    def process_job(self, document_id: UUID, job_id: UUID) -> IngestionJob:
        """Render and optionally visually index all pages for a queued document."""
        document = self._repo.get_document(document_id)
        if document is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")

        job = self._repo.get_job(job_id)
        if job is None:
            raise NotFoundError(f"Ingestion job '{job_id}' was not found.")

        started_at = datetime.now(UTC)
        self._repo.update_document_status(
            document_id,
            DocumentStatus.PROCESSING,
            error_message=None,
            updated_at=started_at,
        )
        self._repo.update_job(
            job_id,
            status=JobStatus.PROCESSING,
            progress_current=0,
            clear_error=True,
            started_at=started_at,
            updated_at=started_at,
        )
        logger.info("Started PDF ingestion job", extra={"job_id": str(job_id)})

        try:
            pdf_bytes = self._storage.get_bytes(source_pdf_key(document_id))
            page_count = self._renderer.inspect_page_count(pdf_bytes)
            if page_count > self._max_pages_per_document:
                raise ValidationError(
                    f"PDF has {page_count} pages, exceeding the limit of "
                    f"{self._max_pages_per_document}."
                )

            self._repo.update_job(job_id, progress_total=page_count)
            self._repo.update_document_status(
                document_id,
                DocumentStatus.PROCESSING,
                page_count=page_count,
                error_message=None,
            )

            rendered_count = 0
            pending_batch: list[tuple[Page, bytes]] = []
            collection_initialized = False

            for rendered in self._renderer.render_pages(pdf_bytes, dpi=self._render_dpi):
                existing_page = self._repo.get_page_by_number(document_id, rendered.page_number)
                page_id = existing_page.id if existing_page is not None else uuid4()
                key = page_image_key(document_id, page_id)

                self._storage.put_bytes(key, rendered.image_bytes)

                page_record = Page(
                    id=page_id,
                    document_id=document_id,
                    page_number=rendered.page_number,
                    image_path=key,
                    width=rendered.width,
                    height=rendered.height,
                    visual_index_status=VisualIndexStatus.PENDING,
                    text_content=(
                        rendered.text_content
                        if rendered.text_content is not None
                        else (existing_page.text_content if existing_page is not None else None)
                    ),
                    created_at=(
                        existing_page.created_at if existing_page is not None else datetime.now(UTC)
                    ),
                )
                persisted_page = self._repo.upsert_page(page_record)
                pending_batch.append((persisted_page, rendered.image_bytes))

                if len(pending_batch) >= self._embedding_batch_size:
                    collection_initialized = self._index_page_batch(
                        pending_batch, collection_initialized
                    )
                    pending_batch.clear()

                rendered_count += 1
                self._repo.update_job(job_id, progress_current=rendered_count)

            if pending_batch:
                collection_initialized = self._index_page_batch(
                    pending_batch, collection_initialized
                )
                pending_batch.clear()

            finished_at = datetime.now(UTC)
            self._repo.update_document_status(
                document_id,
                DocumentStatus.READY,
                page_count=rendered_count,
                error_message=None,
                updated_at=finished_at,
            )
            completed_job = self._repo.update_job(
                job_id,
                status=JobStatus.READY,
                progress_current=rendered_count,
                progress_total=rendered_count,
                clear_error=True,
                finished_at=finished_at,
                updated_at=finished_at,
            )
            logger.info("Completed PDF ingestion job", extra={"job_id": str(job_id)})
            return completed_job
        except Exception as exc:
            safe_message = (
                str(exc)
                if isinstance(
                    exc,
                    (
                        PdfRenderError,
                        ValidationError,
                        NotFoundError,
                        StorageError,
                        EmbeddingProviderError,
                        VectorStoreError,
                    ),
                )
                else "Ingestion failed due to an unexpected processing error."
            )
            finished_at = datetime.now(UTC)
            logger.error(
                "PDF ingestion job failed: %s",
                type(exc).__name__,
                extra={"job_id": str(job_id)},
            )
            self._repo.update_document_status(
                document_id,
                DocumentStatus.FAILED,
                error_message=safe_message,
                updated_at=finished_at,
            )
            return self._repo.update_job(
                job_id,
                status=JobStatus.FAILED,
                error_message=safe_message,
                finished_at=finished_at,
                updated_at=finished_at,
            )


class DocumentService:
    """Shared application service for document lifecycle, jobs, and page access."""

    def __init__(
        self,
        *,
        repository: MetadataRepository,
        storage: ObjectStorage,
        renderer: PdfRenderer,
        job_queue: JobQueue,
        vector_deleter: VectorIndexDeleter | None = None,
        max_upload_size_bytes: int = 50 * 1024 * 1024,
        max_pages_per_document: int = 200,
    ) -> None:
        self._repo = repository
        self._storage = storage
        self._renderer = renderer
        self._queue = job_queue
        self._vector_deleter = vector_deleter or NoopVectorIndexDeleter()
        self._max_upload_size_bytes = max_upload_size_bytes
        self._max_pages_per_document = max_pages_per_document

    def upload_document(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> UploadResult:
        """Validate, deduplicate, persist source PDF, and enqueue async ingestion."""
        safe_name, mime_type, content_sha256 = validate_pdf_upload(
            filename=filename,
            content_type=content_type,
            data=data,
            max_size_bytes=self._max_upload_size_bytes,
        )

        try:
            page_count = self._renderer.inspect_page_count(data)
        except PdfRenderError as exc:
            raise ValidationError(str(exc)) from exc

        if page_count > self._max_pages_per_document:
            raise ValidationError(
                f"PDF contains {page_count} pages, exceeding the maximum allowed "
                f"{self._max_pages_per_document} pages."
            )

        existing = self._repo.get_document_by_sha256(content_sha256)
        if existing is not None:
            if existing.status == DocumentStatus.FAILED:
                # Re-store source PDF if missing and schedule a retry job idempotently
                pdf_key = source_pdf_key(existing.id)
                if not self._storage.exists(pdf_key):
                    self._storage.put_bytes(pdf_key, data)
                retried_doc, retry_job = self._enqueue_retry(existing)
                return UploadResult(document=retried_doc, job=retry_job, deduplicated=True)

            latest_job = self._repo.get_latest_job_for_document(existing.id)
            if latest_job is None:
                now = datetime.now(UTC)
                latest_job = self._repo.create_job(
                    IngestionJob(
                        id=uuid4(),
                        document_id=existing.id,
                        status=JobStatus(existing.status.value),
                        progress_current=existing.page_count
                        if existing.status == DocumentStatus.READY
                        else 0,
                        progress_total=existing.page_count,
                        error_message=existing.error_message,
                        started_at=existing.created_at,
                        finished_at=(
                            existing.updated_at if existing.status == DocumentStatus.READY else None
                        ),
                        created_at=now,
                        updated_at=now,
                    )
                )
            return UploadResult(document=existing, job=latest_job, deduplicated=True)

        now = datetime.now(UTC)
        document_id = uuid4()
        pdf_key = source_pdf_key(document_id)
        self._storage.put_bytes(pdf_key, data)

        document = Document(
            id=document_id,
            filename=safe_name,
            content_sha256=content_sha256,
            mime_type=mime_type,
            file_size_bytes=len(data),
            page_count=page_count,
            status=DocumentStatus.QUEUED,
            error_message=None,
            created_at=now,
            updated_at=now,
        )
        try:
            persisted_doc = self._repo.create_document(document)
        except Exception:
            self._storage.delete_prefix(document_prefix(document_id))
            raise

        job = IngestionJob(
            id=uuid4(),
            document_id=persisted_doc.id,
            status=JobStatus.QUEUED,
            progress_current=0,
            progress_total=page_count,
            error_message=None,
            started_at=None,
            finished_at=None,
            created_at=now,
            updated_at=now,
        )
        persisted_job = self._repo.create_job(job)

        try:
            self._queue.enqueue_ingestion(persisted_doc.id, persisted_job.id)
        except Exception as exc:
            fail_time = datetime.now(UTC)
            msg = "Failed to enqueue ingestion job."
            self._repo.update_document_status(
                persisted_doc.id,
                DocumentStatus.FAILED,
                error_message=msg,
                updated_at=fail_time,
            )
            self._repo.update_job(
                persisted_job.id,
                status=JobStatus.FAILED,
                error_message=msg,
                finished_at=fail_time,
                updated_at=fail_time,
            )
            raise VisuRAGError(msg) from exc

        # Refresh in case a synchronous test queue processed the job immediately
        current_doc = self._repo.get_document(persisted_doc.id) or persisted_doc
        current_job = self._repo.get_job(persisted_job.id) or persisted_job
        return UploadResult(document=current_doc, job=current_job, deduplicated=False)

    def _enqueue_retry(self, document: Document) -> tuple[Document, IngestionJob]:
        now = datetime.now(UTC)
        updated_doc = self._repo.update_document_status(
            document.id,
            DocumentStatus.QUEUED,
            error_message=None,
            updated_at=now,
        )
        job = self._repo.create_job(
            IngestionJob(
                id=uuid4(),
                document_id=document.id,
                status=JobStatus.QUEUED,
                progress_current=0,
                progress_total=document.page_count,
                error_message=None,
                started_at=None,
                finished_at=None,
                created_at=now,
                updated_at=now,
            )
        )
        try:
            self._queue.enqueue_ingestion(document.id, job.id)
        except Exception as exc:
            fail_time = datetime.now(UTC)
            msg = "Failed to enqueue retry ingestion job."
            self._repo.update_document_status(
                document.id,
                DocumentStatus.FAILED,
                error_message=msg,
                updated_at=fail_time,
            )
            self._repo.update_job(
                job.id,
                status=JobStatus.FAILED,
                error_message=msg,
                finished_at=fail_time,
                updated_at=fail_time,
            )
            raise VisuRAGError(msg) from exc

        current_doc = self._repo.get_document(document.id) or updated_doc
        current_job = self._repo.get_job(job.id) or job
        return current_doc, current_job

    def retry_document(self, document_id: UUID) -> tuple[Document, IngestionJob]:
        """Retry ingestion for a failed document."""
        document = self._repo.get_document(document_id)
        if document is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")
        if document.status != DocumentStatus.FAILED:
            raise ConflictError(
                f"Document is currently '{document.status.value}'; "
                "only failed documents can be retried."
            )
        if not self._storage.exists(source_pdf_key(document_id)):
            raise ConflictError("Original PDF source file is unavailable for retry.")
        return self._enqueue_retry(document)

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Document]:
        bounded_limit = max(1, min(limit, 100))
        bounded_offset = max(0, offset)
        return self._repo.list_documents(status=status, limit=bounded_limit, offset=bounded_offset)

    def get_document(self, document_id: UUID) -> Document:
        document = self._repo.get_document(document_id)
        if document is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")
        return document

    def get_document_detail(self, document_id: UUID) -> DocumentDetail:
        document = self.get_document(document_id)
        latest_job = self._repo.get_latest_job_for_document(document_id)
        pages = self._repo.list_pages(document_id)
        return DocumentDetail(document=document, latest_job=latest_job, pages=pages)

    def get_job(self, job_id: UUID) -> IngestionJob:
        job = self._repo.get_job(job_id)
        if job is None:
            raise NotFoundError(f"Ingestion job '{job_id}' was not found.")
        return job

    def get_page(self, page_id: UUID) -> Page:
        page = self._repo.get_page(page_id)
        if page is None:
            raise NotFoundError(f"Page '{page_id}' was not found.")
        return page

    def get_page_image(self, page_id: UUID) -> tuple[bytes, str]:
        """Load the rendered PNG bytes for a page without exposing internal storage keys."""
        page = self.get_page(page_id)
        image_bytes = self._storage.get_bytes(page.image_path)
        return image_bytes, "image/png"

    def delete_document(self, document_id: UUID) -> None:
        """Delete document metadata, pages, jobs, vectors, source PDF, and rendered page images."""
        document = self._repo.get_document(document_id)
        if document is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")

        self._vector_deleter.delete_document_vectors(document_id)
        self._storage.delete_prefix(document_prefix(document_id))
        self._repo.delete_document(document_id)
