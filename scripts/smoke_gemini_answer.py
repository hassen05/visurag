"""Live Gemini vision smoke test using credentials configured in .env.

Exercises the real end-to-end pipeline (PyMuPDF rendering -> Qdrant in-memory retrieval ->
AnswerService -> GeminiVisionAnswerProvider -> strict citation validation & abstention).
Never prints or logs API keys.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pymupdf
from qdrant_client import QdrantClient

from visurag.answer.factory import create_answer_provider
from visurag.application.answer import AnswerService
from visurag.application.documents import DocumentService, IngestionService
from visurag.application.search import SearchService
from visurag.config import Settings
from visurag.database.memory import InMemoryMetadataRepository
from visurag.domain.models import AnswerStatus
from visurag.embeddings.mock import MockVisualEmbeddingProvider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage


def _build_demo_pdf() -> bytes:
    doc = pymupdf.open()
    try:
        p1 = doc.new_page(width=540, height=360)
        p1.insert_text(
            (40, 60),
            "VisuRAG Annual Energy Report 2026\n\n"
            "Total Solar Generation: 420 GWh\n"
            "Peak Quarter: Q3 (155 GWh)\n"
            "YoY Growth: +18.5%",
            fontsize=16,
        )
        p2 = doc.new_page(width=540, height=360)
        p2.insert_text(
            (40, 60),
            "Regional Grid Capacity Summary\n\n"
            "North Region Capacity: 4.2 GW\n"
            "South Region Capacity: 3.8 GW",
            fontsize=16,
        )
        return doc.tobytes()
    finally:
        doc.close()


def main() -> int:
    settings = Settings()
    answer_provider = create_answer_provider(settings)
    if not answer_provider.is_configured or answer_provider.is_mock:
        print(
            f"Live provider not configured (provider={answer_provider.provider_name}, "
            f"model={answer_provider.model_name}). Set VISURAG_ANSWER_PROVIDER=gemini and "
            "VISURAG_ANSWER_API_KEY in .env.",
            file=sys.stderr,
        )
        return 1

    print(
        f"Running live multimodal smoke test with provider={answer_provider.provider_name} "
        f"model={answer_provider.model_name}"
    )

    with tempfile.TemporaryDirectory(prefix="visurag-gemini-smoke-") as tmp_dir:
        repo = InMemoryMetadataRepository()
        storage = LocalFileStorage(Path(tmp_dir) / "storage")
        renderer = PyMuPdfRenderer()
        emb_provider = MockVisualEmbeddingProvider()
        vector_store = QdrantVectorStore(
            collection_name="gemini_smoke_pages",
            client=QdrantClient(":memory:"),
        )
        ingestion = IngestionService(
            repository=repo,
            storage=storage,
            renderer=renderer,
            embedding_provider=emb_provider,
            vector_store=vector_store,
            render_dpi=120,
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
            default_limit=5,
            max_limit=10,
        )
        answer_service = AnswerService(
            search_service=search_service,
            document_service=doc_service,
            answer_provider=answer_provider,
            max_evidence_pages=4,
        )

        doc_service.upload_document(
            filename="annual-energy-2026.pdf",
            content_type="application/pdf",
            data=_build_demo_pdf(),
        )

        # 1. Grounded answerable question
        q1 = "What was the total solar generation in 2026 and which quarter was the peak?"
        r1 = answer_service.answer(query=q1, limit=2)
        print(f"\n[Q1] {q1}")
        print(f"  status: {r1.status.value}")
        print(f"  answer: {r1.answer}")
        print(f"  citations: {[(c.filename, c.page_number) for c in r1.citations]}")
        assert r1.status == AnswerStatus.ANSWERED, f"Expected ANSWERED, got {r1}"
        assert any(c.page_number == 1 for c in r1.citations), f"Expected page 1 citation: {r1}"
        assert r1.answer is not None and "420" in r1.answer, f"Expected 420 in answer: {r1.answer}"

        # 2. Unanswerable question -> must abstain cleanly
        q2 = "What is the CEO's favorite ice cream flavor?"
        r2 = answer_service.answer(query=q2, limit=2)
        print(f"\n[Q2] {q2}")
        print(f"  status: {r2.status.value}")
        print(f"  message: {r2.message}")
        print(f"  citations: {r2.citations}")
        assert r2.status == AnswerStatus.INSUFFICIENT_EVIDENCE, (
            f"Expected INSUFFICIENT_EVIDENCE, got {r2}"
        )
        assert r2.answer is None
        assert r2.citations == []

    print("\nLive Gemini smoke test PASSED (grounded answer + verified citation + abstention).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
