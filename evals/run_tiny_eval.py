"""Tiny self-contained retrieval evaluation script (Milestone 2 plumbing baseline).

Generates a small synthetic 2-document PDF corpus in a temporary directory, ingests it
through the real PyMuPDF + Qdrant multivector pipeline, runs labeled queries, and reports
Recall@1, Recall@5, Recall@10, MRR@10, and latency.

IMPORTANT: When run with `--provider mock` (default), results validate retrieval pipeline
plumbing only and must NOT be reported as real semantic visual retrieval accuracy.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import pymupdf
from qdrant_client import QdrantClient

from visurag.application.documents import DocumentService, IngestionService
from visurag.application.search import SearchService
from visurag.config import Settings
from visurag.database.memory import InMemoryMetadataRepository
from visurag.embeddings.factory import create_embedding_provider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.metrics import RetrievalEvalCase, summarize_retrieval_metrics
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage


def _build_synthetic_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page(width=480, height=320)
            page.insert_text((40, 80), text, fontsize=16)
        return doc.tobytes()
    finally:
        doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tiny VisuRAG retrieval evaluation.")
    parser.add_argument(
        "--provider",
        choices=["mock", "colqwen", "colpali"],
        default="mock",
        help="Embedding provider to evaluate (default: mock).",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    settings = Settings(
        _env_file=None,
        embedding_provider=args.provider,
        embedding_device=args.device,
        embedding_batch_size=args.batch_size,
        pdf_render_dpi=96,
    )
    provider = create_embedding_provider(settings)

    with tempfile.TemporaryDirectory(prefix="visurag-eval-") as tmp_dir:
        repo = InMemoryMetadataRepository()
        storage = LocalFileStorage(Path(tmp_dir) / "storage")
        renderer = PyMuPdfRenderer()
        vector_store = QdrantVectorStore(
            collection_name="tiny_eval_pages",
            client=QdrantClient(":memory:"),
        )
        ingestion = IngestionService(
            repository=repo,
            storage=storage,
            renderer=renderer,
            embedding_provider=provider,
            vector_store=vector_store,
            render_dpi=settings.pdf_render_dpi,
            embedding_batch_size=settings.embedding_batch_size,
        )
        queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=True)
        docs = DocumentService(
            repository=repo,
            storage=storage,
            renderer=renderer,
            job_queue=queue,
            vector_deleter=vector_store,
        )
        search = SearchService(
            repository=repo,
            embedding_provider=provider,
            vector_store=vector_store,
            default_limit=10,
            max_limit=20,
        )

        corpus = {
            "energy-report.pdf": _build_synthetic_pdf(
                [
                    "Cover: Annual Energy Report 2026",
                    "Chart: Solar Output GWh by Quarter (Q1: 120, Q2: 185, Q3: 210, Q4: 140)",
                    "Table: Regional Grid Capacity (North: 4.2 GW, South: 3.8 GW)",
                ]
            ),
            "finance-brief.pdf": _build_synthetic_pdf(
                [
                    "Executive Summary: Fiscal Year Revenue",
                    "Table: Operating Expenses (R&D: $18M, Ops: $12M, Sales: $9M)",
                ]
            ),
        }

        ingest_start = time.perf_counter()
        total_pages = 0
        for filename, pdf_bytes in corpus.items():
            uploaded = docs.upload_document(
                filename=filename,
                content_type="application/pdf",
                data=pdf_bytes,
            )
            total_pages += uploaded.document.page_count
        ingest_elapsed = time.perf_counter() - ingest_start

        cases = [
            RetrievalEvalCase(
                case_id="tiny-1",
                question="Show the solar output chart by quarter",
                expected_pages=(("energy-report.pdf", 2),),
            ),
            RetrievalEvalCase(
                case_id="tiny-2",
                question="Find regional grid capacity table",
                expected_pages=(("energy-report.pdf", 3),),
            ),
            RetrievalEvalCase(
                case_id="tiny-3",
                question="What are operating expenses for R&D and Ops?",
                expected_pages=(("finance-brief.pdf", 2),),
            ),
        ]

        latencies_ms: list[float] = []
        scored_pairs: list[tuple[list[tuple[str, int]], tuple[tuple[str, int], ...]]] = []
        for case in cases:
            q_start = time.perf_counter()
            out = search.search(query=case.question, limit=10)
            latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
            retrieved = [(r.filename, r.page_number) for r in out.results]
            scored_pairs.append((retrieved, case.expected_pages))

        summary = summarize_retrieval_metrics(scored_pairs)

    if provider.is_mock:
        print("=== MOCK / PLUMBING MODE (NOT REAL SEMANTIC VISUAL RETRIEVAL) ===")
    else:
        print(
            f"=== REAL VISUAL RETRIEVAL EVAL ({provider.provider_name}: {provider.model_name}) ==="
        )
    print(f"Cases: {summary.total_cases} | Pages indexed: {total_pages}")
    print(
        f"Ingestion time: {ingest_elapsed:.3f}s ({ingest_elapsed / max(1, total_pages):.3f}s/page)"
    )
    print(f"Recall@1:  {summary.recall_at_1:.4f}")
    print(f"Recall@5:  {summary.recall_at_5:.4f}")
    print(f"Recall@10: {summary.recall_at_10:.4f}")
    print(f"MRR@10:    {summary.mrr_at_10:.4f}")
    print(f"Median query latency: {statistics.median(latencies_ms):.2f} ms")


if __name__ == "__main__":
    main()
