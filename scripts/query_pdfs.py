"""Query a local folder of PDFs end-to-end using VisuRAG's real services (no Docker needed).

Example:
  backend/.venv/bin/python scripts/query_pdfs.py \
    --pdf-dir data/samples/excerpts \
    --embedding-provider jina \
    --mode visual \
    --query "What share of global electricity did data centres account for?"
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from qdrant_client import QdrantClient

from visurag.answer.factory import create_answer_provider
from visurag.application.answer import AnswerService
from visurag.application.documents import DocumentService, IngestionService
from visurag.application.search import SearchService
from visurag.config import Settings
from visurag.database.memory import InMemoryMetadataRepository
from visurag.domain.models import SearchMode
from visurag.embeddings.factory import create_embedding_provider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest and query a folder of PDFs with VisuRAG.")
    parser.add_argument("--pdf-dir", type=Path, required=True, help="Directory containing PDFs.")
    parser.add_argument(
        "--embedding-provider",
        choices=["env", "mock", "jina", "colqwen", "colpali"],
        default="env",
    )
    parser.add_argument("--mode", choices=["visual", "hybrid", "text"], default="visual")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--query", action="append", required=True, help="Question(s) to ask.")
    args = parser.parse_args()

    pdf_files = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {args.pdf_dir}", file=sys.stderr)
        return 1

    base = Settings()
    updates: dict[str, object] = {"pdf_render_dpi": args.dpi}
    if args.embedding_provider != "env":
        updates["embedding_provider"] = args.embedding_provider
    settings = base.model_copy(update=updates)

    emb_provider = create_embedding_provider(settings)
    ans_provider = create_answer_provider(settings)
    print(
        f"Config: embedding={emb_provider.provider_name} ({emb_provider.model_name}, "
        f"mock={emb_provider.is_mock}) | answer={ans_provider.provider_name} "
        f"({ans_provider.model_name}) | mode={args.mode}"
    )

    with tempfile.TemporaryDirectory(prefix="visurag-query-") as tmp_dir:
        repo = InMemoryMetadataRepository()
        storage = LocalFileStorage(Path(tmp_dir) / "storage")
        renderer = PyMuPdfRenderer()
        vector_store = QdrantVectorStore(
            collection_name="visurag_cli_pages",
            client=QdrantClient(":memory:"),
        )
        ingestion = IngestionService(
            repository=repo,
            storage=storage,
            renderer=renderer,
            embedding_provider=emb_provider,
            vector_store=vector_store,
            render_dpi=settings.pdf_render_dpi,
            max_pages_per_document=settings.max_pages_per_document,
            embedding_batch_size=settings.embedding_batch_size,
        )
        queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=True)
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
            embedding_provider=emb_provider,
            vector_store=vector_store,
            default_limit=args.top_k,
            max_limit=max(20, args.top_k),
        )
        answer_service = AnswerService(
            search_service=search_service,
            document_service=doc_service,
            answer_provider=ans_provider,
            max_evidence_pages=min(args.top_k, settings.max_answer_evidence_pages),
        )

        t0 = time.perf_counter()
        total_pages = 0
        for pdf_path in pdf_files:
            res = doc_service.upload_document(
                filename=pdf_path.name,
                content_type="application/pdf",
                data=pdf_path.read_bytes(),
            )
            total_pages += res.document.page_count
            print(
                f"Ingested {pdf_path.name}: {res.document.page_count} pages "
                f"(status={res.document.status.value})"
            )
        elapsed = time.perf_counter() - t0
        print(f"Total ingestion: {total_pages} pages in {elapsed:.2f}s\n")

        mode_enum = SearchMode(args.mode)
        for idx, question in enumerate(args.query, start=1):
            q_start = time.perf_counter()
            out = answer_service.answer(query=question, limit=args.top_k, mode=mode_enum)
            q_ms = (time.perf_counter() - q_start) * 1000.0
            print(f"=== Q{idx}: {question} ({q_ms:.0f} ms) ===")
            print(f"Status: {out.status.value}")
            top_pages = [(e.filename, e.page_number, round(e.score, 3)) for e in out.evidence]
            print(f"Retrieved pages: {top_pages}")
            if out.answer:
                print(f"Answer: {out.answer}")
                print(f"Citations: {[(c.filename, c.page_number) for c in out.citations]}")
            else:
                print(f"Message: {out.message}")
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
