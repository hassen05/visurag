"""Versioned VisuRAG evaluation runner comparing visual, text, and hybrid retrieval
and separately measuring grounded answer citation validity and abstention accuracy.

Usage:
  python evals/run_eval.py --embedding-provider mock --output-md evals/REPORT.md
  python evals/run_eval.py --embedding-provider mock --eval-answers \\
      --answer-mode hybrid --output-md evals/REPORT.md
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf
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
from visurag.retrieval.metrics import (
    AnswerCaseObservation,
    AnswerMetricsSummary,
    RetrievalMetricsSummary,
    percentile,
    summarize_answer_metrics,
    summarize_retrieval_metrics,
)
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage

DEFAULT_DATASET = Path(__file__).resolve().parent / "dataset.v1.jsonl"


def _draw_bar_chart_page(
    doc: pymupdf.Document,
    title: str,
    subtitle: str,
    bars: list[tuple[str, float]],
    unit: str,
) -> None:
    page = doc.new_page(width=600, height=400)
    page.insert_text((36, 44), title, fontsize=16)
    page.insert_text((36, 68), subtitle, fontsize=12)
    max_val = max(val for _, val in bars) or 1.0
    base_y = 320.0
    for idx, (label, val) in enumerate(bars):
        x0 = 60.0 + idx * 120.0
        bar_h = (val / max_val) * 180.0
        rect = pymupdf.Rect(x0, base_y - bar_h, x0 + 68.0, base_y)
        page.draw_rect(rect, color=(0.1, 0.35, 0.65), fill=(0.25, 0.55, 0.85))
        page.insert_text((x0 + 8, base_y - bar_h - 8), f"{val:g} {unit}", fontsize=10)
        page.insert_text((x0 + 18, base_y + 18), label, fontsize=11)


def _add_text_page(doc: pymupdf.Document, title: str, lines: list[str]) -> None:
    page = doc.new_page(width=600, height=400)
    page.insert_text((36, 48), title, fontsize=16)
    y = 88
    for line in lines:
        page.insert_text((36, y), line, fontsize=12)
        y += 24


def build_benchmark_corpus() -> dict[str, bytes]:
    """Build the deterministic 4-PDF (13-page) benchmark corpus matching dataset.v1.jsonl."""
    corpus: dict[str, bytes] = {}

    # 1. energy-report-2026.pdf (4 pages)
    d1 = pymupdf.open()
    _add_text_page(
        d1,
        "Annual Energy Report 2026 — Cover",
        [
            "Prepared by Grid Operations & Renewables Analytics.",
            "Covers solar generation, regional grid capacity, and wind output.",
        ],
    )
    _draw_bar_chart_page(
        d1,
        "Solar Generation by Quarter (2026)",
        "Total Solar Generation: 420 GWh | Peak Quarter: Q3 (155 GWh)",
        [("Q1", 80), ("Q2", 110), ("Q3", 155), ("Q4", 75)],
        "GWh",
    )
    _add_text_page(
        d1,
        "Regional Grid Capacity Table (2026)",
        [
            "Region         | Installed Capacity | Reserve Margin",
            "North Region   | 4.2 GW             | 14.5%",
            "South Region   | 3.8 GW             | 12.1%",
            "Coastal Region | 2.9 GW             | 16.0%",
        ],
    )
    _draw_bar_chart_page(
        d1,
        "Wind Generation by Quarter (2026)",
        "Total Wind Generation: 510 GWh across onshore and offshore sites",
        [("Q1", 145), ("Q2", 115), ("Q3", 95), ("Q4", 155)],
        "GWh",
    )
    corpus["energy-report-2026.pdf"] = d1.tobytes()
    d1.close()

    # 2. finance-brief-2026.pdf (3 pages)
    d2 = pymupdf.open()
    _add_text_page(
        d2,
        "Fiscal Year 2026 Financial Brief — Executive Summary",
        [
            "Consolidated Revenue: $142.0M (+14.2% YoY)",
            "Annual Gross Margin: 64.5%",
            "Free Cash Flow: $29.8M",
        ],
    )
    _add_text_page(
        d2,
        "Q4 2026 Operating Expenses Table",
        [
            "Department         | Q4 Expense ($M) | Share",
            "R&D                | $18.4M          | 44.3%",
            "Operations         | $13.1M          | 31.6%",
            "Sales & Support    | $10.0M          | 24.1%",
        ],
    )
    _add_text_page(
        d2,
        "Capital Allocation Notes",
        [
            "Grid modernization capex totaled $21.0M in FY2026.",
            "No share buybacks were authorized during Q4.",
        ],
    )
    corpus["finance-brief-2026.pdf"] = d2.tobytes()
    d2.close()

    # 3. turbine-spec-v3.pdf (3 pages)
    d3 = pymupdf.open()
    _add_text_page(
        d3,
        "Turbine Model TX-900 Engineering Specification v3",
        [
            "Document Control: Revision 3.0 — Thermal & Mechanical Systems.",
            "Applies to utility-scale combined-cycle installations.",
        ],
    )
    p2 = d3.new_page(width=600, height=400)
    p2.insert_text((36, 44), "Primary Cooling Loop Diagram", fontsize=16)
    p2.draw_rect(pymupdf.Rect(50, 90, 230, 180), color=(0.2, 0.2, 0.2), fill=(0.92, 0.96, 1.0))
    p2.insert_text((65, 130), "Reactor Core", fontsize=12)
    p2.insert_text((65, 152), "Max Coolant Temp: 315 C", fontsize=11)
    p2.draw_rect(pymupdf.Rect(330, 90, 520, 180), color=(0.2, 0.2, 0.2), fill=(0.95, 0.98, 0.92))
    p2.insert_text((345, 130), "Heat Exchanger", fontsize=12)
    p2.insert_text((345, 152), "Nominal Pressure: 15.5 MPa", fontsize=11)
    p2.draw_line((230, 135), (330, 135), color=(0.8, 0.2, 0.2), width=2)
    p2.insert_text(
        (50, 230),
        "Safety specification: Cooling loop temperature limit must not exceed 315 C.",
        fontsize=12,
    )
    _add_text_page(
        d3,
        "Turbine Mechanical Operating Limits Table",
        [
            "Parameter                 | Rated Value",
            "Turbine Shaft RPM (Peak)  | 3600 RPM",
            "Continuous Output         | 185 MW",
            "Bearing Oil Pressure      | 0.35 MPa",
        ],
    )
    corpus["turbine-spec-v3.pdf"] = d3.tobytes()
    d3.close()

    # 4. storage-benchmark-2026.pdf (3 pages)
    d4 = pymupdf.open()
    _add_text_page(
        d4,
        "Utility Battery Storage Benchmark 2026 — Overview",
        [
            "Evaluates 4-hour LFP grid-scale battery enclosures across 12 months.",
        ],
    )
    _draw_bar_chart_page(
        d4,
        "Battery Storage Round-Trip Efficiency by Site",
        "Fleet Average Round-Trip Efficiency: 88.2%",
        [("Site A", 88.9), ("Site B", 87.6), ("Site C", 88.2), ("Site D", 88.1)],
        "%",
    )
    _add_text_page(
        d4,
        "Cycle Life & Warranty Terms",
        [
            "Manufacturer Warranty: 6000 full charge cycles before capacity drops below 80%.",
            "Ambient operating range: -10 C to 45 C with active liquid thermal control.",
        ],
    )
    corpus["storage-benchmark-2026.pdf"] = d4.tobytes()
    d4.close()

    return corpus


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


@dataclass(frozen=True)
class RetrievalModeReport:
    mode: str
    retrieval_method: str
    is_mock: bool
    summary: RetrievalMetricsSummary
    p50_ms: float
    p95_ms: float


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def format_markdown_report(
    *,
    dataset_name: str,
    embedding_provider: str,
    embedding_model: str,
    is_mock_embedding: bool,
    total_docs: int,
    total_pages: int,
    ingest_seconds: float,
    storage_bytes: int,
    retrieval_reports: list[RetrievalModeReport],
    answer_summary: AnswerMetricsSummary | None,
    answer_provider: str | None,
    answer_model: str | None,
    answer_mode: str | None,
    answer_p50_ms: float | None,
    answer_p95_ms: float | None,
) -> str:
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    ms_per_page = (ingest_seconds / max(1, total_pages)) * 1000.0
    kb_per_page = (storage_bytes / max(1, total_pages)) / 1024.0

    lines = [
        "# VisuRAG Evaluation Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Corpus:** {total_docs} PDFs ({total_pages} rendered pages)",
        f"- **Visual Embedding Provider:** `{embedding_provider}` (`{embedding_model}`)"
        + (" — **MOCK / PLUMBING MODE**" if is_mock_embedding else ""),
        "",
        "## 1. Ingestion & Storage Footprint",
        "",
        "| Metric | Measured Value |",
        "|---|---|",
        f"| Total ingestion time | {ingest_seconds:.3f} s |",
        f"| Ingestion time per page | {ms_per_page:.1f} ms/page |",
        f"| Total local storage (PDFs + PNGs) | {storage_bytes / 1024.0:.1f} KB |",
        f"| Storage footprint per page | {kb_per_page:.1f} KB/page |",
        "",
        "## 2. Retrieval Evaluation (Separate from Answer Generation)",
        "",
        (
            "> Scores compare visual-only, text-only (PyMuPDF BM25), and hybrid (RRF) "
            "on answerable questions only."
        ),
    ]
    if is_mock_embedding:
        lines.append(
            "> **Note:** `visual` and `hybrid` ran with `MockVisualEmbeddingProvider` "
            "(`visual_mock` / `hybrid_mock`). Mock visual scores validate retrieval "
            "plumbing only and must not be interpreted as ColQwen/ColPali accuracy."
        )

    lines.extend(
        [
            "",
            (
                "| Mode | Retrieval Method | Cases | Recall@1 | Recall@5 | Recall@10 | "
                "MRR@10 | p50 Latency | p95 Latency |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rep in retrieval_reports:
        lines.append(
            f"| `{rep.mode}` | `{rep.retrieval_method}` | {rep.summary.total_cases} | "
            f"{rep.summary.recall_at_1:.4f} | {rep.summary.recall_at_5:.4f} | "
            f"{rep.summary.recall_at_10:.4f} | {rep.summary.mrr_at_10:.4f} | "
            f"{rep.p50_ms:.2f} ms | {rep.p95_ms:.2f} ms |"
        )

    lines.extend(["", "## 3. Grounded Answer Evaluation (Separate from Retrieval)", ""])
    if answer_summary is None:
        lines.append("Answer evaluation was not run in this execution (pass `--eval-answers`).")
    else:
        s = answer_summary
        lines.extend(
            [
                f"- **Vision Answer Provider:** `{answer_provider}` (`{answer_model}`)",
                f"- **Retrieval Mode Feeding Answerer:** `{answer_mode}`",
                "",
                "| Metric | Measured Value |",
                "|---|---|",
                (
                    f"| Total questions evaluated | {s.total_cases} "
                    f"({s.answerable_cases} answerable, {s.unanswerable_cases} unanswerable) |"
                ),
                f"| Citation validity rate (within retrieved) | {s.citation_validity_rate:.4f} |",
                f"| Page citation precision (expected pages) | {s.citation_precision:.4f} |",
                f"| Answerable expected-fact hit rate | {s.answerable_fact_hit_rate:.4f} |",
                f"| Unanswerable abstention accuracy | {s.abstention_accuracy:.4f} |",
                f"| Answer latency p50 / p95 | {answer_p50_ms:.1f} ms / {answer_p95_ms:.1f} ms |",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VisuRAG retrieval & answer evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--embedding-provider",
        choices=["mock", "jina", "colqwen", "colpali"],
        default="mock",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--eval-answers",
        action="store_true",
        help="Also run grounded answer evaluation (separate from retrieval metrics).",
    )
    parser.add_argument(
        "--answer-provider",
        choices=["env", "mock", "gemini"],
        default="env",
        help="Vision answer provider when --eval-answers is set (default: env from .env).",
    )
    parser.add_argument(
        "--answer-mode",
        choices=["visual", "text", "hybrid"],
        default="hybrid",
        help="Retrieval mode feeding the answer service during answer evaluation.",
    )
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    base_settings = Settings()
    settings = base_settings.model_copy(
        update={
            "embedding_provider": args.embedding_provider,
            "embedding_device": args.device,
            "embedding_batch_size": args.batch_size,
            "pdf_render_dpi": 120,
            **({"answer_provider": args.answer_provider} if args.answer_provider != "env" else {}),
        }
    )

    emb_provider = create_embedding_provider(settings)
    dataset = load_dataset(args.dataset)
    corpus = build_benchmark_corpus()

    with tempfile.TemporaryDirectory(prefix="visurag-eval-v1-") as tmp_dir:
        storage_root = Path(tmp_dir) / "storage"
        repo = InMemoryMetadataRepository()
        storage = LocalFileStorage(storage_root)
        renderer = PyMuPdfRenderer()
        vector_store = QdrantVectorStore(
            collection_name="visurag_eval_v1",
            client=QdrantClient(":memory:"),
        )
        ingestion = IngestionService(
            repository=repo,
            storage=storage,
            renderer=renderer,
            embedding_provider=emb_provider,
            vector_store=vector_store,
            render_dpi=settings.pdf_render_dpi,
            embedding_batch_size=settings.embedding_batch_size,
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
            default_limit=10,
            max_limit=20,
        )

        # 1. Ingestion & storage metrics
        ingest_start = time.perf_counter()
        total_pages = 0
        for filename, pdf_bytes in corpus.items():
            uploaded = doc_service.upload_document(
                filename=filename,
                content_type="application/pdf",
                data=pdf_bytes,
            )
            total_pages += uploaded.document.page_count
        ingest_seconds = time.perf_counter() - ingest_start
        storage_bytes = _dir_size_bytes(storage_root)

        # 2. Retrieval evaluation (answerable cases only, comparing visual / text / hybrid)
        answerable_rows = [row for row in dataset if row.get("answerable", True)]
        retrieval_reports: list[RetrievalModeReport] = []

        for mode in (SearchMode.VISUAL, SearchMode.TEXT, SearchMode.HYBRID):
            latencies_ms: list[float] = []
            scored_pairs: list[tuple[list[tuple[str, int]], list[tuple[str, int]]]] = []
            last_method = mode.value
            last_is_mock = False
            for row in answerable_rows:
                t0 = time.perf_counter()
                out = search_service.search(query=row["question"], limit=10, mode=mode)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                last_method = out.retrieval_method.value
                last_is_mock = out.is_mock
                retrieved = [(r.filename, r.page_number) for r in out.results]
                expected = [(row["document_id"], int(p)) for p in row["expected_pages"]]
                scored_pairs.append((retrieved, expected))

            retrieval_reports.append(
                RetrievalModeReport(
                    mode=mode.value,
                    retrieval_method=last_method,
                    is_mock=last_is_mock,
                    summary=summarize_retrieval_metrics(scored_pairs),
                    p50_ms=percentile(latencies_ms, 50),
                    p95_ms=percentile(latencies_ms, 95),
                )
            )

        # 3. Optional separate grounded answer evaluation
        answer_summary: AnswerMetricsSummary | None = None
        answer_provider_name: str | None = None
        answer_model_name: str | None = None
        answer_p50_ms: float | None = None
        answer_p95_ms: float | None = None

        if args.eval_answers:
            ans_provider = create_answer_provider(settings)
            if not ans_provider.is_configured:
                raise SystemExit(
                    f"Answer provider '{ans_provider.provider_name}' is not configured."
                )
            answer_provider_name = ans_provider.provider_name
            answer_model_name = ans_provider.model_name
            ans_service = AnswerService(
                search_service=search_service,
                document_service=doc_service,
                answer_provider=ans_provider,
                max_evidence_pages=min(3, settings.max_answer_evidence_pages),
            )
            observations: list[AnswerCaseObservation] = []
            ans_latencies_ms: list[float] = []
            mode_enum = SearchMode(args.answer_mode)

            for row in dataset:
                t0 = time.perf_counter()
                out = ans_service.answer(query=row["question"], limit=3, mode=mode_enum)
                ans_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                observations.append(
                    AnswerCaseObservation(
                        case_id=row["id"],
                        answerable=bool(row.get("answerable", True)),
                        status=out.status,
                        answer_text=out.answer,
                        expected_fact_tokens=tuple(row.get("expected_facts", [])),
                        expected_citations=tuple(
                            (c["document_id"], int(c["page_number"]))
                            for c in row.get("expected_citations", [])
                        ),
                        emitted_citations=tuple((c.filename, c.page_number) for c in out.citations),
                        retrieved_pages=tuple((e.filename, e.page_number) for e in out.evidence),
                    )
                )

            answer_summary = summarize_answer_metrics(observations)
            answer_p50_ms = percentile(ans_latencies_ms, 50)
            answer_p95_ms = percentile(ans_latencies_ms, 95)

    markdown = format_markdown_report(
        dataset_name=args.dataset.name,
        embedding_provider=emb_provider.provider_name,
        embedding_model=emb_provider.model_name,
        is_mock_embedding=emb_provider.is_mock,
        total_docs=len(corpus),
        total_pages=total_pages,
        ingest_seconds=ingest_seconds,
        storage_bytes=storage_bytes,
        retrieval_reports=retrieval_reports,
        answer_summary=answer_summary,
        answer_provider=answer_provider_name,
        answer_model=answer_model_name,
        answer_mode=args.answer_mode if args.eval_answers else None,
        answer_p50_ms=answer_p50_ms,
        answer_p95_ms=answer_p95_ms,
    )
    print(markdown)
    if args.output_md is not None:
        args.output_md.write_text(markdown, encoding="utf-8")
        print(f"Wrote evaluation report to {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
