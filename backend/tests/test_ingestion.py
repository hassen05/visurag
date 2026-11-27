"""Unit and integration tests for PDF validation, PyMuPDF rendering, and ingestion services."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import pymupdf
import pytest

from visurag.application.documents import DocumentService, IngestionService
from visurag.database.memory import InMemoryMetadataRepository
from visurag.domain.errors import ConflictError, NotFoundError, PdfRenderError, ValidationError
from visurag.domain.models import DocumentStatus, JobStatus, RenderedPage
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.storage import LocalFileStorage, page_image_key, source_pdf_key

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a real multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page(width=400, height=300)
            page.insert_text((40, 80), text, fontsize=16)
        return doc.tobytes()
    finally:
        doc.close()


class RecordingVectorDeleter:
    def __init__(self) -> None:
        self.deleted_document_ids: list[UUID] = []

    def delete_document_vectors(self, document_id: UUID) -> None:
        self.deleted_document_ids.append(document_id)


class FlakyPageTwoRenderer:
    """Renders page 1 cleanly then fails on page 2 once, succeeding on subsequent attempts."""

    def __init__(self) -> None:
        self._inner = PyMuPdfRenderer()
        self.should_fail = True

    def inspect_page_count(self, pdf_bytes: bytes) -> int:
        return self._inner.inspect_page_count(pdf_bytes)

    def render_pages(self, pdf_bytes: bytes, *, dpi: int = 150) -> Iterator[RenderedPage]:
        for rendered in self._inner.render_pages(pdf_bytes, dpi=dpi):
            if self.should_fail and rendered.page_number == 2:
                raise PdfRenderError("Simulated transient render failure on page 2.")
            yield rendered


def test_pymupdf_renderer_renders_pages_and_rejects_corrupt_bytes() -> None:
    renderer = PyMuPdfRenderer()
    pdf_bytes = make_pdf_bytes(["Chart Page 1", "Table Page 2"])

    assert renderer.inspect_page_count(pdf_bytes) == 2
    pages = list(renderer.render_pages(pdf_bytes, dpi=96))
    assert len(pages) == 2
    assert [p.page_number for p in pages] == [1, 2]
    for page in pages:
        assert page.image_bytes.startswith(PNG_MAGIC)
        assert page.width > 0
        assert page.height > 0

    with pytest.raises(PdfRenderError):
        renderer.inspect_page_count(b"%PDF-1.7\ncorrupted garbage")


def test_upload_async_ingestion_deduplication_and_deletion(tmp_path: Path) -> None:
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(tmp_path / "storage")
    renderer = PyMuPdfRenderer()
    vector_deleter = RecordingVectorDeleter()
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        render_dpi=96,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=False)
    docs = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        vector_deleter=vector_deleter,
        max_upload_size_bytes=5 * 1024 * 1024,
        max_pages_per_document=10,
    )

    pdf_bytes = make_pdf_bytes(["Quarterly Revenue", "Energy Output"])

    # 1. Upload queues job without synchronously rendering pages
    upload = docs.upload_document(
        filename="../../unsafe/path/annual-report.pdf",
        content_type="application/pdf; charset=binary",
        data=pdf_bytes,
    )
    assert upload.deduplicated is False
    assert upload.document.filename == "annual-report.pdf"
    assert upload.document.status == DocumentStatus.QUEUED
    assert upload.document.page_count == 2
    assert upload.job.status == JobStatus.QUEUED
    assert upload.job.progress_current == 0
    assert upload.job.progress_total == 2
    assert storage.exists(source_pdf_key(upload.document.id))
    assert repo.list_pages(upload.document.id) == []

    # 2. Worker processes queued job asynchronously
    assert queue.drain() == 1
    detail = docs.get_document_detail(upload.document.id)
    assert detail.document.status == DocumentStatus.READY
    assert detail.latest_job is not None
    assert detail.latest_job.status == JobStatus.READY
    assert detail.latest_job.progress_current == 2
    assert detail.latest_job.progress_total == 2
    assert [p.page_number for p in detail.pages] == [1, 2]

    for page in detail.pages:
        img_bytes, media_type = docs.get_page_image(page.id)
        assert media_type == "image/png"
        assert img_bytes.startswith(PNG_MAGIC)

    # 3. Re-uploading identical content is idempotent (no duplicate document or pages)
    duplicate = docs.upload_document(
        filename="renamed-copy.pdf",
        content_type="application/pdf",
        data=pdf_bytes,
    )
    assert duplicate.deduplicated is True
    assert duplicate.document.id == upload.document.id
    assert len(docs.list_documents()) == 1
    assert len(repo.list_pages(upload.document.id)) == 2

    # 4. Deletion removes metadata, vectors, source PDF, and all page images
    page_keys = [page_image_key(upload.document.id, p.id) for p in detail.pages]
    docs.delete_document(upload.document.id)
    assert vector_deleter.deleted_document_ids == [upload.document.id]
    assert not storage.exists(source_pdf_key(upload.document.id))
    for key in page_keys:
        assert not storage.exists(key)
    assert docs.list_documents() == []
    with pytest.raises(NotFoundError):
        docs.get_document(upload.document.id)


def test_failed_job_retry_preserves_stable_document_and_page_ids(tmp_path: Path) -> None:
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(tmp_path / "storage")
    flaky_renderer = FlakyPageTwoRenderer()
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=flaky_renderer,
        render_dpi=96,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=False)
    docs = DocumentService(
        repository=repo,
        storage=storage,
        renderer=flaky_renderer,
        job_queue=queue,
    )

    pdf_bytes = make_pdf_bytes(["Page One", "Page Two"])
    upload = docs.upload_document(
        filename="flaky.pdf",
        content_type="application/pdf",
        data=pdf_bytes,
    )
    queue.drain()

    failed_doc = docs.get_document(upload.document.id)
    assert failed_doc.status == DocumentStatus.FAILED
    assert failed_doc.error_message == "Simulated transient render failure on page 2."
    pages_after_fail = repo.list_pages(upload.document.id)
    assert len(pages_after_fail) == 1
    original_page_one_id = pages_after_fail[0].id

    # Fix renderer and retry
    flaky_renderer.should_fail = False
    retried_doc, retry_job = docs.retry_document(upload.document.id)
    assert retried_doc.status == DocumentStatus.QUEUED
    assert retry_job.id != upload.job.id
    queue.drain()

    ready_detail = docs.get_document_detail(upload.document.id)
    assert ready_detail.document.status == DocumentStatus.READY
    assert ready_detail.document.error_message is None
    assert [p.page_number for p in ready_detail.pages] == [1, 2]
    assert ready_detail.pages[0].id == original_page_one_id

    # Retrying an already ready document is rejected
    with pytest.raises(ConflictError):
        docs.retry_document(upload.document.id)


def test_upload_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(tmp_path / "storage")
    renderer = PyMuPdfRenderer()
    queue = InMemoryJobQueue()
    docs = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        max_upload_size_bytes=1024 * 1024,
        max_pages_per_document=2,
    )

    valid_pdf = make_pdf_bytes(["Single page"])

    with pytest.raises(ValidationError, match="Only PDF files"):
        docs.upload_document(filename="notes.txt", content_type="text/plain", data=valid_pdf)

    with pytest.raises(ValidationError, match="empty"):
        docs.upload_document(filename="empty.pdf", content_type="application/pdf", data=b"")

    with pytest.raises(ValidationError, match="Invalid file signature"):
        docs.upload_document(
            filename="fake.pdf",
            content_type="application/pdf",
            data=b"not actually a pdf",
        )

    with pytest.raises(ValidationError, match="Malformed"):
        docs.upload_document(
            filename="broken.pdf",
            content_type="application/pdf",
            data=b"%PDF-1.7\nnot a valid xref table",
        )

    with pytest.raises(ValidationError, match="maximum allowed size"):
        docs.upload_document(
            filename="huge.pdf",
            content_type="application/pdf",
            data=b"%PDF-1.7" + b"0" * (1024 * 1024),
        )

    too_many_pages = make_pdf_bytes(["P1", "P2", "P3"])
    with pytest.raises(ValidationError, match="exceeding the maximum allowed 2 pages"):
        docs.upload_document(
            filename="long.pdf",
            content_type="application/pdf",
            data=too_many_pages,
        )
