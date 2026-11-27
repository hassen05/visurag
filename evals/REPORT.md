# VisuRAG Evaluation Report

- **Generated:** 2026-11-27 17:00:56 UTC
- **Dataset:** `dataset.v1.jsonl`
- **Corpus:** 4 PDFs (13 rendered pages)
- **Visual Embedding Provider:** `jina` (`jina-embeddings-v4`)

## 1. Ingestion & Storage Footprint

| Metric | Measured Value |
|---|---|
| Total ingestion time | 15.372 s |
| Ingestion time per page | 1182.5 ms/page |
| Total local storage (PDFs + PNGs) | 338.8 KB |
| Storage footprint per page | 26.1 KB/page |

## 2. Retrieval Evaluation (Separate from Answer Generation)

> Scores compare visual-only, text-only (PyMuPDF BM25), and hybrid (RRF) on answerable questions only.

| Mode | Retrieval Method | Cases | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 Latency | p95 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `visual` | `visual` | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 663.23 ms | 2889.35 ms |
| `text` | `text` | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.58 ms | 3.85 ms |
| `hybrid` | `hybrid` | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 547.22 ms | 2318.37 ms |

## 3. Grounded Answer Evaluation (Separate from Retrieval)

- **Vision Answer Provider:** `gemini` (`gemini-3.5-flash-lite`)
- **Retrieval Mode Feeding Answerer:** `visual`

| Metric | Measured Value |
|---|---|
| Total questions evaluated | 12 (9 answerable, 3 unanswerable) |
| Citation validity rate (within retrieved) | 1.0000 |
| Page citation precision (expected pages) | 1.0000 |
| Answerable expected-fact hit rate | 1.0000 |
| Unanswerable abstention accuracy | 1.0000 |
| Answer latency p50 / p95 | 2791.3 ms / 12031.6 ms |
