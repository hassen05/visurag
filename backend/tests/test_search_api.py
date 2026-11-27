"""REST API integration tests for POST /api/v1/search with Qdrant in-memory backend."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from visurag.api.app import create_app
from visurag.application.documents import DocumentService, IngestionService
from visurag.application.health import HealthService
from visurag.application.search import SearchService
from visurag.config import Settings
from visurag.database.memory import InMemoryMetadataRepository
from visurag.embeddings.mock import MockVisualEmbeddingProvider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_pdf(title: str, page_count: int = 2) -> bytes:
    doc = pymupdf.open()
    try:
        for idx in range(page_count):
            page = doc.new_page(width=320, height=240)
            page.insert_text((30, 60), f"{title} — Page {idx + 1}", fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


def _make_client(tmp_path: Path) -> tuple[TestClient, InMemoryJobQueue]:
    settings = Settings(
        _env_file=None,
        env="test",
        storage_root=tmp_path / "storage",
        default_search_limit=5,
        max_search_limit=10,
        pdf_render_dpi=96,
    )
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(settings.storage_root)
    renderer = PyMuPdfRenderer()
    provider = MockVisualEmbeddingProvider()
    vector_store = QdrantVectorStore(
        collection_name="test_search_api",
        client=QdrantClient(":memory:"),
    )
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=provider,
        vector_store=vector_store,
        render_dpi=settings.pdf_render_dpi,
        embedding_batch_size=2,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=False)
    doc_service = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        vector_deleter=vector_store,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        max_pages_per_document=settings.max_pages_per_document,
    )
    search_service = SearchService(
        repository=repo,
        embedding_provider=provider,
        vector_store=vector_store,
        default_limit=settings.default_search_limit,
        max_limit=settings.max_search_limit,
    )
    app = create_app(
        settings=settings,
        health_service=HealthService(probes=[]),
        document_service=doc_service,
        search_service=search_service,
    )
    return TestClient(app), queue


def test_search_api_end_to_end_filter_preview_and_delete(tmp_path: Path) -> None:
    client, queue = _make_client(tmp_path)

    res_a = client.post(
        "/api/v1/documents",
        files={"file": ("energy-report.pdf", _make_pdf("Energy", 2), "application/pdf")},
    )
    res_b = client.post(
        "/api/v1/documents",
        files={"file": ("finance-report.pdf", _make_pdf("Finance", 2), "application/pdf")},
    )
    assert res_a.status_code == 202
    assert res_b.status_code == 202
    doc_a_id = res_a.json()["document"]["id"]
    doc_b_id = res_b.json()["document"]["id"]

    assert queue.drain() == 2

    # Unfiltered search returns ranked pages across both documents
    search_res = client.post(
        "/api/v1/search",
        json={"query": "annual energy production chart", "limit": 3, "document_ids": []},
    )
    assert search_res.status_code == 200
    body = search_res.json()
    assert body["query"] == "annual energy production chart"
    assert body["is_mock"] is True
    assert body["retrieval_method"] == "visual_mock"
    assert body["embedding_provider"] == "mock"
    assert "not calibrated probabilities" in body["score_note"]
    assert len(body["results"]) == 3

    first = body["results"][0]
    assert first["page_number"] >= 1
    assert first["retrieval_method"] == "visual_mock"
    assert first["image_url"] == f"/api/v1/pages/{first['page_id']}/image"
    assert "image_path" not in first

    # Image URL from search result resolves to valid PNG bytes
    img_res = client.get(first["image_url"])
    assert img_res.status_code == 200
    assert img_res.content.startswith(PNG_MAGIC)

    # Filtered search restricted to doc_b only
    filtered_res = client.post(
        "/api/v1/search",
        json={"query": "quarterly revenue", "limit": 5, "document_ids": [doc_b_id]},
    )
    assert filtered_res.status_code == 200
    filtered_results = filtered_res.json()["results"]
    assert len(filtered_results) == 2
    assert all(r["document_id"] == doc_b_id for r in filtered_results)
    assert all(r["filename"] == "finance-report.pdf" for r in filtered_results)

    # Deleting doc_a removes its vectors so search no longer returns doc_a pages
    assert client.delete(f"/api/v1/documents/{doc_a_id}").status_code == 204
    post_delete = client.post(
        "/api/v1/search",
        json={"query": "annual energy production chart", "limit": 10, "document_ids": []},
    )
    assert post_delete.status_code == 200
    assert all(r["document_id"] == doc_b_id for r in post_delete.json()["results"])


def test_search_api_validation_errors(tmp_path: Path) -> None:
    client, _queue = _make_client(tmp_path)

    empty_res = client.post("/api/v1/search", json={"query": "   ", "limit": 5})
    assert empty_res.status_code == 400

    limit_res = client.post("/api/v1/search", json={"query": "chart", "limit": 999})
    assert limit_res.status_code == 400
