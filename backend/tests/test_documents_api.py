"""REST API integration tests for Milestone 1 PDF ingestion endpoints."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pymupdf
from fastapi.testclient import TestClient

from visurag.api.app import create_app
from visurag.application.documents import DocumentService, IngestionService
from visurag.application.health import HealthService
from visurag.config import Settings
from visurag.database.memory import InMemoryMetadataRepository
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.storage import LocalFileStorage

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_pdf_bytes(page_count: int = 2) -> bytes:
    doc = pymupdf.open()
    try:
        for idx in range(page_count):
            page = doc.new_page(width=320, height=240)
            page.insert_text((30, 60), f"VisuRAG Test Page {idx + 1}", fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


def _build_test_harness(
    tmp_path: Path,
    *,
    max_upload_size_mb: int = 5,
    max_pages_per_document: int = 10,
) -> tuple[TestClient, InMemoryJobQueue, Path]:
    storage_dir = tmp_path / "secret_internal_storage_dir"
    settings = Settings(
        _env_file=None,
        env="test",
        storage_root=storage_dir,
        max_upload_size_mb=max_upload_size_mb,
        max_pages_per_document=max_pages_per_document,
        pdf_render_dpi=96,
    )
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(storage_dir)
    renderer = PyMuPdfRenderer()
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        render_dpi=settings.pdf_render_dpi,
        max_pages_per_document=settings.max_pages_per_document,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=False)
    doc_service = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        max_pages_per_document=settings.max_pages_per_document,
    )
    app = create_app(
        settings=settings,
        health_service=HealthService(probes=[]),
        document_service=doc_service,
    )
    return TestClient(app), queue, storage_dir


def test_full_upload_ingest_page_preview_and_delete_flow(tmp_path: Path) -> None:
    client, queue, storage_dir = _build_test_harness(tmp_path)
    pdf_bytes = _make_pdf_bytes(page_count=2)

    # Upload PDF
    upload_res = client.post(
        "/api/v1/documents",
        files={"file": ("quarterly-chart.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 202
    upload_body = upload_res.json()
    assert upload_body["deduplicated"] is False
    doc_id = upload_body["document"]["id"]
    job_id = upload_body["job"]["id"]
    assert upload_body["document"]["status"] == "queued"
    assert upload_body["job"]["status"] == "queued"

    # Run queued background ingestion job
    assert queue.drain() == 1

    # Job endpoint shows completed progress
    job_res = client.get(f"/api/v1/jobs/{job_id}")
    assert job_res.status_code == 200
    assert job_res.json()["status"] == "ready"
    assert job_res.json()["progress_current"] == 2
    assert job_res.json()["progress_total"] == 2

    # List documents with status filter
    list_res = client.get("/api/v1/documents", params={"status": "ready"})
    assert list_res.status_code == 200
    assert list_res.json()["count"] == 1
    assert list_res.json()["documents"][0]["id"] == doc_id

    # Document detail returns 1-based pages and NEVER leaks internal storage paths
    detail_res = client.get(f"/api/v1/documents/{doc_id}")
    assert detail_res.status_code == 200
    detail_text = detail_res.text
    assert str(storage_dir) not in detail_text
    assert "image_path" not in detail_text
    assert "source.pdf" not in detail_text

    pages = detail_res.json()["pages"]
    assert [p["page_number"] for p in pages] == [1, 2]
    page_id = pages[0]["id"]
    assert pages[0]["image_url"] == f"/api/v1/pages/{page_id}/image"

    # Page metadata endpoint
    page_meta_res = client.get(f"/api/v1/pages/{page_id}")
    assert page_meta_res.status_code == 200
    assert "image_path" not in page_meta_res.text
    assert page_meta_res.json()["page_number"] == 1

    # Page image endpoint serves valid PNG bytes
    image_res = client.get(f"/api/v1/pages/{page_id}/image")
    assert image_res.status_code == 200
    assert image_res.headers["content-type"] == "image/png"
    assert image_res.content.startswith(PNG_MAGIC)

    # Duplicate upload returns 200 OK with deduplicated=True
    dup_res = client.post(
        "/api/v1/documents",
        files={"file": ("quarterly-chart-copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_res.status_code == 200
    assert dup_res.json()["deduplicated"] is True
    assert dup_res.json()["document"]["id"] == doc_id

    # Retry on ready document returns 409 Conflict
    retry_ready_res = client.post(f"/api/v1/documents/{doc_id}/retry")
    assert retry_ready_res.status_code == 409

    # Delete removes document, pages, jobs, and local files
    delete_res = client.delete(f"/api/v1/documents/{doc_id}")
    assert delete_res.status_code == 204
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404
    assert client.get(f"/api/v1/pages/{page_id}").status_code == 404
    assert client.get(f"/api/v1/pages/{page_id}/image").status_code == 404
    assert not (storage_dir / "documents" / doc_id).exists()


def test_api_validation_and_not_found_errors(tmp_path: Path) -> None:
    client, _queue, _storage_dir = _build_test_harness(
        tmp_path,
        max_upload_size_mb=1,
        max_pages_per_document=2,
    )

    # Non-PDF MIME rejected with 400
    non_pdf = client.post(
        "/api/v1/documents",
        files={"file": ("image.png", PNG_MAGIC, "image/png")},
    )
    assert non_pdf.status_code == 400
    assert "Only PDF files" in non_pdf.json()["detail"]

    # Malformed PDF rejected with 400
    corrupt = client.post(
        "/api/v1/documents",
        files={"file": ("corrupt.pdf", b"%PDF-1.7\nbroken", "application/pdf")},
    )
    assert corrupt.status_code == 400

    # Excessive page count rejected with 400
    too_long = client.post(
        "/api/v1/documents",
        files={"file": ("long.pdf", _make_pdf_bytes(page_count=3), "application/pdf")},
    )
    assert too_long.status_code == 400

    # Oversize upload rejected with 400
    oversize = client.post(
        "/api/v1/documents",
        files={"file": ("huge.pdf", b"%PDF-1.7" + b"0" * (1024 * 1024), "application/pdf")},
    )
    assert oversize.status_code == 400

    # Missing IDs return 404
    missing_id = uuid4()
    assert client.get(f"/api/v1/documents/{missing_id}").status_code == 404
    assert client.delete(f"/api/v1/documents/{missing_id}").status_code == 404
    assert client.post(f"/api/v1/documents/{missing_id}/retry").status_code == 404
    assert client.get(f"/api/v1/jobs/{missing_id}").status_code == 404
    assert client.get(f"/api/v1/pages/{missing_id}").status_code == 404
    assert client.get(f"/api/v1/pages/{missing_id}/image").status_code == 404
