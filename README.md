# VisuRAG

**VisuRAG** is a self-hostable, MCP-native visual document retrieval and intelligence server. It ingests PDF documents asynchronously, renders pages to PNG images, indexes page multivectors in Qdrant, and exposes retrieval, evidence viewing, deterministic calculation verification, and grounded multimodal QA through both a REST API and a FastMCP server.

> **Status:** MVP complete (Milestones 0–6 implemented). See [evals/REPORT.md](evals/REPORT.md) for measured benchmark results and [Known Limitations](#known-limitations) below.

## Architecture & Engineering Choices

- **Backend:** Python 3.11+ / FastAPI with explicit `domain/`, `application/`, and infrastructure adapter boundaries (enforced by `backend/tests/test_architecture.py`).
- **Metadata DB:** PostgreSQL (`psycopg` v3) — source of truth for `documents`, `pages`, `ingestion_jobs`, and persisted `query_history`.
- **Vector Index:** Qdrant — stores page-level multivector representations (`MAX_SIM`) and minimal ID payloads only (`document_id`, `page_id`, `page_number`; never image bytes or filesystem paths).
- **Async Job Queue:** **Redis + RQ** — chosen over Celery as the single queue system for MVP simplicity and low operational overhead.
- **File Storage:** Local filesystem volume behind an `ObjectStorage` interface (`LocalFileStorage` with UUID keys, atomic writes, and path-traversal guards; swappable for S3/MinIO later).
- **Visual Embeddings:** Replaceable `VisualEmbeddingProvider` adapter supporting:
  - **Cloud (0 GB local weights):** `JinaVisualEmbeddingProvider` (`VISURAG_EMBEDDING_PROVIDER=jina`, `jina-embeddings-v4` late-interaction multivectors via `httpx`).
  - **Local (self-hosted):** `ColQwenEmbeddingProvider` (`VISURAG_EMBEDDING_PROVIDER=colqwen` or `colpali`).
  - **Mock / Offline:** `MockVisualEmbeddingProvider` (`VISURAG_EMBEDDING_PROVIDER=mock`, clearly labeled `visual_mock`).
- **Text & Hybrid Retrieval:** Optional PyMuPDF text extraction + pure-Python BM25 lexical ranking and Reciprocal Rank Fusion (`mode: visual | text | hybrid`).
- **Grounded Multimodal Answers:** Replaceable `VisionAnswerProvider` adapter (`GeminiVisionAnswerProvider` over `httpx` with `x-goog-api-key` header auth and strict JSON schema, plus `MockVisionAnswerProvider`), backed by `AnswerService` enforcing strict citation verification against retrieved pages and automatic `insufficient_evidence` abstention.
- **MCP Server:** FastMCP (`python -m visurag.mcp`) sharing the exact same `DocumentService`, `SearchService`, and `CalculationService` as REST.
- **Frontend:** React 18 + TypeScript + Vite + Tailwind CSS (`Documents`, `Search` with `Visual / Hybrid / Text` modes and persisted **Recent History**, `Document Detail`, `Settings`, and modal page viewer).

## Quick Start (Docker Compose)

1. Copy the example environment file and configure your keys (e.g. `VISURAG_ANSWER_PROVIDER=gemini` and `VISURAG_ANSWER_API_KEY`):

   ```bash
   cp .env.example .env
   ```

2. Validate and launch the full stack (PostgreSQL, Redis, Qdrant, FastAPI backend, RQ worker, React frontend):

   ```bash
   docker compose config --quiet
   docker compose up --build
   ```

3. Verify service health:

   ```bash
   curl http://localhost:8000/health/live
   curl http://localhost:8000/health/ready
   ```

4. Open the web UI at `http://localhost:5173`.

## Demo Workflow

1. Open **Documents** (`http://localhost:5173`) and upload one or more PDF files (`POST /api/v1/documents`).
2. Watch status transition through `queued` → `processing` → `ready` (or inspect error messages and click **Retry** if a job fails).
3. Click any document to open **Document Detail** and browse 1-based rendered page images.
4. Switch to **Search**, enter a question about a chart/table/diagram, choose `top-k` and an optional document filter, and click **Search & Answer** (`POST /api/v1/answer`) or **Retrieve Pages Only** (`POST /api/v1/search`).
5. Click any citation pill or page thumbnail to open the full original PNG page image for manual verification.
6. Optionally verify arithmetic derived from chart/table numbers via `POST /api/v1/calculate` or the MCP `verify_calculation` tool (safe AST-restricted arithmetic; no `eval`/`exec`).

## REST API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/documents` | Upload PDF (validated MIME, `%PDF-`, size, page count) and enqueue async ingestion |
| `GET` | `/api/v1/documents` | List documents with optional `status`, `limit`, `offset` |
| `GET` | `/api/v1/documents/{id}` | Document metadata, latest job progress, and 1-based page list |
| `POST` | `/api/v1/documents/{id}/retry` | Retry a failed ingestion job preserving stable document/page IDs |
| `DELETE` | `/api/v1/documents/{id}` | Delete metadata, Qdrant vectors, source PDF, and rendered page PNGs |
| `GET` | `/api/v1/jobs/{id}` | Ingestion job status and per-page progress |
| `GET` | `/api/v1/pages/{id}` | Page metadata (no internal paths) |
| `GET` | `/api/v1/pages/{id}/image` | Original rendered PNG page image |
| `POST` | `/api/v1/search` | Page retrieval (`mode`: `visual`, `text`, or `hybrid`) |
| `POST` | `/api/v1/answer` | Grounded multimodal answer with verified citations and abstention |
| `GET` | `/api/v1/history` | List persisted search and grounded-answer history (newest first) |
| `GET` | `/api/v1/history/{id}` | Retrieve a single saved history entry |
| `DELETE` | `/api/v1/history/{id}` | Delete a single history entry (`DELETE /api/v1/history` clears all) |
| `POST` | `/api/v1/calculate` | Safe AST-restricted arithmetic and structured operations |
| `GET` | `/api/v1/settings` | Non-secret runtime configuration summary |
| `GET` | `/health/live` | API liveness check |
| `GET` | `/health/ready` | PostgreSQL, Redis, and Qdrant readiness check |

## Connecting a Local MCP Client

VisuRAG exposes five MCP tools sharing the exact same application services as REST:
- `list_documents` — list PDFs with status filter and pagination
- `search_documents` — visual page search returning ranked page IDs, scores, MCP image resource URIs (`visurag://pages/{page_id}/image`), and REST fallback URLs (`/api/v1/pages/{page_id}/image`)
- `get_page` — structured page metadata with optional inline PNG MCP `ImageContent` (`include_image=true`)
- `get_document_metadata` — document metadata, ingestion job progress, and 1-based page list
- `verify_calculation` — safe AST-restricted arithmetic & structured operations (no `eval`/`exec`)

Run over **stdio** (recommended for local clients such as Claude Desktop, Cursor, or Antigravity):

```bash
cd backend
source .venv/bin/activate
python -m visurag.mcp --transport stdio
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "visurag": {
      "command": "/path/to/visurag/backend/.venv/bin/python",
      "args": ["-m", "visurag.mcp", "--transport", "stdio"],
      "env": {
        "VISURAG_DATABASE_URL": "postgresql://visurag:change_me_postgres_password@localhost:5432/visurag",
        "VISURAG_REDIS_URL": "redis://localhost:6379/0",
        "VISURAG_QDRANT_URL": "http://localhost:6333",
        "VISURAG_STORAGE_ROOT": "/path/to/visurag/data/storage",
        "VISURAG_EMBEDDING_PROVIDER": "mock"
      }
    }
  }
}
```

Or serve over Streamable HTTP:

```bash
python -m visurag.mcp --transport streamable-http --host 127.0.0.1 --port 8001
```

## Local Development & Verification

### Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -e ".[dev]"

ruff check src tests
ruff format --check src tests
pytest -v
```

### Frontend

```bash
cd frontend
npm install
npm run lint
npm run typecheck
npm run build
```

### Evaluation Harness

See [evals/README.md](evals/README.md) and measured results in [evals/REPORT.md](evals/REPORT.md):

```bash
# Offline retrieval plumbing check (mock embeddings)
backend/.venv/bin/python evals/run_eval.py --embedding-provider mock --output-md evals/REPORT.md

# Full live evaluation (Jina v4 visual retrieval + Gemini grounded answers)
backend/.venv/bin/python evals/run_eval.py --embedding-provider jina --eval-answers --answer-mode visual --output-md evals/REPORT.md
```

## Hardware Requirements & Model Notes

- **Cloud visual embeddings (`VISURAG_EMBEDDING_PROVIDER=jina` — 0 GB local weights, no GPU):**
  Set in `.env`:
  ```dotenv
  VISURAG_EMBEDDING_PROVIDER=jina
  VISURAG_EMBEDDING_MODEL=jina-embeddings-v4
  VISURAG_EMBEDDING_API_KEY=your_jina_api_key
  ```
  Uses Jina Embeddings v4 (`return_multivector=true`) over `httpx` and stores 128-dim page multivectors in Qdrant.
- **Local visual embeddings (`VISURAG_EMBEDDING_PROVIDER=colqwen` or `colpali`):**
  Install the optional ML extra (`pip install -e ".[visual-models]"`), then set `VISURAG_EMBEDDING_PROVIDER=colqwen` (or `colpali`), `VISURAG_EMBEDDING_DEVICE=cuda` (or `cpu`), and `VISURAG_EMBEDDING_BATCH_SIZE`.
  - **GPU (recommended for local visual models):** NVIDIA GPU with >= 8–16 GB VRAM (`bfloat16`) for responsive multi-page PDF indexing.
  - **CPU mode:** Supported for small corpora/testing, but encoding pages with ColQwen2/ColPali on CPU is significantly slower than GPU execution.
- **Core stack without local visual models (ingestion, Qdrant, REST, MCP, Jina or BM25 text retrieval, Gemini vision QA):** Runs comfortably on CPU with ~2–4 GB RAM and no GPU.

## Known Limitations

- **Page-level retrieval only in MVP:** Visual retrieval ranks whole PDF pages; sub-page region/bounding-box cropping is intentionally deferred past MVP.
- **Ranking scores are not probabilities:** Qdrant MaxSim, BM25, and RRF scores are ranking scores only.
- **Mock embedding mode:** When `VISURAG_EMBEDDING_PROVIDER=mock` is active, search responses explicitly carry `is_mock: true` and `retrieval_method: "visual_mock"` (or `"hybrid_mock"`). Mock embeddings test plumbing only and do not provide semantic visual similarity.
- **Arithmetic verification scope:** `verify_calculation` / `/api/v1/calculate` verifies math on supplied numeric inputs; it cannot guarantee that values were read without error from a chart.
- **Vision answer providers:** `gemini` and `mock` adapters are implemented; `anthropic` and `openai` config values cleanly report unconfigured until their adapters are added.
- **PDF-only ingestion:** Non-PDF formats and password-protected PDFs are rejected with clear validation errors.
