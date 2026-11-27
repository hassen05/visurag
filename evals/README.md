# VisuRAG Evaluation Suite

This directory contains the versioned evaluation dataset, benchmark runners, and measured evaluation report.

## Files

- `dataset.v1.jsonl` — Versioned 12-question benchmark set across 4 multi-page PDFs (9 answerable questions spanning charts, tables, diagrams, and text, plus 3 explicitly `unanswerable` questions to measure abstention).
- `dataset.example.jsonl` — Minimal schema reference example.
- `run_eval.py` — Full reproducible evaluation harness comparing `visual`, `text` (PyMuPDF BM25), and `hybrid` (RRF) retrieval separately from grounded multimodal answer evaluation, recording latency percentiles (`p50`/`p95`), ingestion speed, and storage footprint per page.
- `run_tiny_eval.py` — Lightweight 3-case plumbing smoke script from Milestone 2.
- `REPORT.md` — Latest measured results produced by `run_eval.py` (actual measured runs only; mock visual mode is explicitly labeled).

## Dataset Format (`JSONL`)

Each line is a JSON object with:
- `id`: unique question identifier
- `question`: natural-language question
- `document_id`: expected source PDF filename
- `expected_pages`: list of 1-based page numbers containing the evidence (empty for unanswerable questions)
- `question_type`: `chart | table | diagram | text | cross-page`
- `answerable`: boolean (`false` for abstention evaluation items)
- `expected_facts`: factual tokens/numbers expected in a grounded answer
- `expected_citations`: list of `{ "document_id": "...", "page_number": 1 }`

## Running Evaluations

Retrieval comparison only (offline, no API key or GPU required):

```bash
backend/.venv/bin/python evals/run_eval.py --embedding-provider mock --output-md evals/REPORT.md
```

Retrieval comparison + live grounded answer evaluation (uses `.env` `VISURAG_ANSWER_PROVIDER` / `VISURAG_ANSWER_API_KEY`):

```bash
backend/.venv/bin/python evals/run_eval.py \
  --embedding-provider mock \
  --eval-answers \
  --answer-provider env \
  --answer-mode hybrid \
  --output-md evals/REPORT.md
```

Real ColQwen2/ColPali visual retrieval evaluation (requires `pip install -e ".[visual-models]"`):

```bash
backend/.venv/bin/python evals/run_eval.py \
  --embedding-provider colqwen \
  --device cuda \
  --batch-size 4 \
  --output-md evals/REPORT.md
```

Retrieval metrics (`Recall@1/5/10`, `MRR@10`, `p50/p95` latency) are always measured and reported separately from answer metrics (`citation_validity_rate`, `citation_precision`, `answerable_fact_hit_rate`, `abstention_accuracy`).
