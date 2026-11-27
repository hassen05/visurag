"""Tests for persisted search and grounded-answer history endpoints (/api/v1/history)."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pymupdf
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from visurag.answer import MockVisionAnswerProvider
from visurag.api.app import create_app
from visurag.application.answer import AnswerService
from visurag.application.documents import DocumentService, IngestionService
from visurag.application.health import HealthService
from visurag.application.history import HistoryService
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
        page.insert_text((30, 60), "Solar output reached 420 GWh in 2026.", fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


def _make_client(tmp_path: Path) -> TestClient:
    storage_dir = tmp_path / "private_history_storage"
    settings = Settings(
        _env_file=None,
        env="test",
        storage_root=storage_dir,
        pdf_render_dpi=96,
    )
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(storage_dir)
    renderer = PyMuPdfRenderer()
    emb_provider = MockVisualEmbeddingProvider()
    vector_store = QdrantVectorStore(
        collection_name="test_history_pages",
        client=QdrantClient(":memory:"),
    )
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=emb_provider,
        vector_store=vector_store,
        render_dpi=settings.pdf_render_dpi,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=True)
    doc_service = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        vector_deleter=vector_store,
    )
    search_service = SearchService(
        repository=repo,
        embedding_provider=emb_provider,
        vector_store=vector_store,
    )
    answer_service = AnswerService(
        search_service=search_service,
        document_service=doc_service,
        answer_provider=MockVisionAnswerProvider(),
    )
    history_service = HistoryService(repo)
    app = create_app(
        settings=settings,
        health_service=HealthService(probes=[]),
        document_service=doc_service,
        search_service=search_service,
        answer_service=answer_service,
        history_service=history_service,
    )
    return TestClient(app)


def test_history_records_search_and_answer_and_supports_delete_clear(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Ingest one PDF
    up = client.post(
        "/api/v1/documents",
        files={"file": ("solar.pdf", _make_pdf(), "application/pdf")},
    )
    assert up.status_code == 202

    # 1. Run a page search -> records 1 'search' entry
    s_res = client.post(
        "/api/v1/search",
        json={"query": "solar output 420 GWh", "limit": 3, "mode": "text"},
    )
    assert s_res.status_code == 200

    # 2. Run a grounded answer -> records 1 'answer' entry (no duplicate search entry)
    a_res = client.post(
        "/api/v1/answer",
        json={"query": "What was solar output?", "limit": 3, "mode": "visual"},
    )
    assert a_res.status_code == 200

    # List history returns newest first (2 entries total)
    list_res = client.get("/api/v1/history")
    assert list_res.status_code == 200
    assert "private_history_storage" not in list_res.text
    assert "image_path" not in list_res.text

    body = list_res.json()
    assert body["count"] == 2
    newest, older = body["entries"][0], body["entries"][1]

    assert newest["kind"] == "answer"
    assert newest["query"] == "What was solar output?"
    assert newest["status"] == "answered"
    assert newest["answer"] is not None
    assert len(newest["citations"]) == 1
    assert len(newest["evidence"]) == 1

    assert older["kind"] == "search"
    assert older["mode"] == "text"
    assert older["status"] == "ok"
    assert older["evidence"][0]["filename"] == "solar.pdf"

    # Fetch single entry
    single = client.get(f"/api/v1/history/{newest['id']}")
    assert single.status_code == 200
    assert single.json()["id"] == newest["id"]

    # Delete single entry
    del_one = client.delete(f"/api/v1/history/{newest['id']}")
    assert del_one.status_code == 204
    assert client.get(f"/api/v1/history/{newest['id']}").status_code == 404
    assert client.delete(f"/api/v1/history/{uuid4()}").status_code == 404

    # Clear remaining entries
    cleared = client.delete("/api/v1/history")
    assert cleared.status_code == 200
    assert cleared.json()["deleted"] == 1
    assert client.get("/api/v1/history").json()["count"] == 0
