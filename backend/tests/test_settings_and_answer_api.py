"""Tests for GET /api/v1/settings and initial POST /api/v1/answer endpoints."""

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


def _make_pdf() -> bytes:
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=320, height=240)
        page.insert_text((30, 60), "Revenue Chart 2026", fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


def _make_client(tmp_path: Path) -> tuple[TestClient, InMemoryJobQueue]:
    settings = Settings(
        _env_file=None,
        env="test",
        storage_root=tmp_path / "private_storage_dir",
        qdrant_api_key="top-secret-qdrant-token",
        answer_api_key="top-secret-llm-key",
        database_url="postgresql://admin:top-secret-db-pass@db:5432/visurag",
        answer_provider="none",
        mcp_enabled=True,
        pdf_render_dpi=96,
    )
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(settings.storage_root)
    renderer = PyMuPdfRenderer()
    provider = MockVisualEmbeddingProvider()
    vector_store = QdrantVectorStore(
        collection_name="test_answer_api",
        client=QdrantClient(":memory:"),
    )
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=provider,
        vector_store=vector_store,
        render_dpi=settings.pdf_render_dpi,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=False)
    doc_service = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        vector_deleter=vector_store,
    )
    search_service = SearchService(
        repository=repo,
        embedding_provider=provider,
        vector_store=vector_store,
    )
    app = create_app(
        settings=settings,
        health_service=HealthService(probes=[]),
        document_service=doc_service,
        search_service=search_service,
    )
    return TestClient(app), queue


def test_settings_endpoint_never_leaks_secrets_or_internal_paths(tmp_path: Path) -> None:
    client, _queue = _make_client(tmp_path)
    res = client.get("/api/v1/settings")

    assert res.status_code == 200
    body_text = res.text
    assert "top-secret-qdrant-token" not in body_text
    assert "top-secret-llm-key" not in body_text
    assert "top-secret-db-pass" not in body_text
    assert "private_storage_dir" not in body_text

    data = res.json()
    assert data["embedding_provider"] == "mock"
    assert data["answer_provider"] == "none"
    assert data["mcp_enabled"] is True


def test_answer_endpoint_handles_empty_index_and_unconfigured_provider(tmp_path: Path) -> None:
    client, queue = _make_client(tmp_path)

    # No documents indexed yet -> insufficient_evidence
    empty_res = client.post("/api/v1/answer", json={"query": "What is Q4 revenue?"})
    assert empty_res.status_code == 200
    empty_data = empty_res.json()
    assert empty_data["status"] == "insufficient_evidence"
    assert empty_data["answer"] is None
    assert empty_data["citations"] == []
    assert empty_data["evidence"] == []

    # Ingest a PDF -> candidate evidence returned with clear provider_not_configured state
    upload_res = client.post(
        "/api/v1/documents",
        files={"file": ("revenue.pdf", _make_pdf(), "application/pdf")},
    )
    assert upload_res.status_code == 202
    assert queue.drain() == 1

    answer_res = client.post("/api/v1/answer", json={"query": "What is Q4 revenue?", "limit": 3})
    assert answer_res.status_code == 200
    data = answer_res.json()
    assert data["status"] == "provider_not_configured"
    assert data["answer"] is None
    assert data["citations"] == []
    assert len(data["evidence"]) == 1
    assert data["evidence"][0]["filename"] == "revenue.pdf"
    assert data["is_mock_retrieval"] is True

    # Empty query rejected with 400
    bad_res = client.post("/api/v1/answer", json={"query": "   "})
    assert bad_res.status_code == 400
