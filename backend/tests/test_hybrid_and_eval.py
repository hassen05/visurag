"""Tests for text extraction, BM25/hybrid retrieval, /api/v1/calculate, and eval metrics."""

from __future__ import annotations

import json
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
from visurag.domain.models import AnswerStatus, RetrievalMethod, SearchMode
from visurag.embeddings.mock import MockVisualEmbeddingProvider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.metrics import (
    AnswerCaseObservation,
    percentile,
    summarize_answer_metrics,
)
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page(width=400, height=300)
            page.insert_text((30, 60), text, fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


def _make_client(tmp_path: Path) -> tuple[TestClient, InMemoryMetadataRepository]:
    settings = Settings(
        _env_file=None,
        env="test",
        storage_root=tmp_path / "storage",
        pdf_render_dpi=96,
    )
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(settings.storage_root)
    renderer = PyMuPdfRenderer()
    provider = MockVisualEmbeddingProvider()
    vector_store = QdrantVectorStore(
        collection_name="test_hybrid_pages",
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
        embedding_provider=provider,
        vector_store=vector_store,
        default_limit=5,
        max_limit=20,
    )
    app = create_app(
        settings=settings,
        health_service=HealthService(probes=[]),
        document_service=doc_service,
        search_service=search_service,
    )
    return TestClient(app), repo


def test_text_extraction_and_visual_text_hybrid_search_modes(tmp_path: Path) -> None:
    client, repo = _make_client(tmp_path)

    upload = client.post(
        "/api/v1/documents",
        files={
            "file": (
                "energy.pdf",
                _make_pdf(
                    [
                        "Cover page introduction",
                        "Solar generation reached 420 GWh in peak quarter Q3",
                        "North Region grid capacity table: 4.2 GW reserve margin",
                    ]
                ),
                "application/pdf",
            )
        },
    )
    assert upload.status_code == 202
    doc_id = upload.json()["document"]["id"]

    # PyMuPDF extracted text_content persisted on pages
    pages = repo.list_pages(repo.list_documents()[0].id)
    assert pages[1].text_content is not None
    assert "420 GWh" in pages[1].text_content

    # 1. Text-only BM25 mode ranks page 2 first for solar query
    text_res = client.post(
        "/api/v1/search",
        json={"query": "solar generation 420 GWh", "limit": 3, "mode": SearchMode.TEXT.value},
    )
    assert text_res.status_code == 200
    text_body = text_res.json()
    assert text_body["retrieval_method"] == RetrievalMethod.TEXT.value
    assert text_body["is_mock"] is False
    assert text_body["results"][0]["page_number"] == 2
    assert text_body["results"][0]["matched_text"] is not None

    # 2. Hybrid mode fuses visual + text rankings via RRF and labels hybrid_mock clearly
    hybrid_res = client.post(
        "/api/v1/search",
        json={
            "query": "North Region grid capacity 4.2 GW",
            "limit": 3,
            "document_ids": [doc_id],
            "mode": SearchMode.HYBRID.value,
        },
    )
    assert hybrid_res.status_code == 200
    hybrid_body = hybrid_res.json()
    assert hybrid_body["retrieval_method"] == RetrievalMethod.HYBRID_MOCK.value
    assert hybrid_body["is_mock"] is True
    assert len(hybrid_body["results"]) == 3


def test_calculate_rest_endpoint_safe_operations_and_rejection(tmp_path: Path) -> None:
    client, _repo = _make_client(tmp_path)

    ok_expr = client.post(
        "/api/v1/calculate",
        json={
            "expression": "(new - old) / old * 100",
            "variables": {"old": 80.0, "new": 120.0},
            "precision": 2,
        },
    )
    assert ok_expr.status_code == 200
    body = ok_expr.json()
    assert body["result"] == 50.0
    assert body["trace"]
    assert "supplied numeric values only" in body["disclaimer"]

    ok_op = client.post(
        "/api/v1/calculate",
        json={"operation": "average", "values": [10.0, 20.0, 30.0]},
    )
    assert ok_op.status_code == 200
    assert ok_op.json()["result"] == 20.0

    bad = client.post(
        "/api/v1/calculate",
        json={"expression": "__import__('os').system('id')"},
    )
    assert bad.status_code == 400


def test_answer_evaluation_metrics_and_percentiles() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0

    summary = summarize_answer_metrics(
        [
            AnswerCaseObservation(
                case_id="c1",
                answerable=True,
                status=AnswerStatus.ANSWERED,
                answer_text="Total solar output was 420 GWh in Q3.",
                expected_fact_tokens=("420", "Q3"),
                expected_citations=(("energy.pdf", 2),),
                emitted_citations=(("energy.pdf", 2),),
                retrieved_pages=(("energy.pdf", 2), ("energy.pdf", 1)),
            ),
            AnswerCaseObservation(
                case_id="c2",
                answerable=False,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer_text=None,
                expected_fact_tokens=(),
                expected_citations=(),
                emitted_citations=(),
                retrieved_pages=(("energy.pdf", 1),),
            ),
        ]
    )
    assert summary.citation_validity_rate == 1.0
    assert summary.citation_precision == 1.0
    assert summary.answerable_fact_hit_rate == 1.0
    assert summary.abstention_accuracy == 1.0


def test_versioned_eval_dataset_schema_is_valid() -> None:
    dataset_path = Path(__file__).resolve().parents[2] / "evals" / "dataset.v1.jsonl"
    assert dataset_path.is_file()
    rows = [
        json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(rows) >= 10
    answerable_count = sum(1 for r in rows if r["answerable"])
    unanswerable_count = sum(1 for r in rows if not r["answerable"])
    assert answerable_count >= 5
    assert unanswerable_count >= 2
    for row in rows:
        assert row["id"]
        assert row["question"]
        assert row["question_type"] in {"chart", "table", "diagram", "text", "cross-page"}
        assert isinstance(row["expected_pages"], list)
        assert isinstance(row["expected_citations"], list)
