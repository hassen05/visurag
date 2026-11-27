# VisuRAG — MVP Product & Engineering Specification

**Working title:** VisuRAG  
**Product:** MCP-native visual document retrieval and intelligence server  
**Status:** MVP specification  
**Primary goal:** Let AI clients retrieve evidence from visually complex PDFs—especially charts, tables, diagrams, and dense layouts—without depending exclusively on OCR and text chunking.

---

## 1. Product vision

VisuRAG is a self-hostable document intelligence service. It ingests PDF documents, indexes pages using visual embeddings, and exposes retrieval and evidence tools through both a REST API and an MCP server.

A user should be able to ask an AI client a question about a collection of PDFs and receive:
- relevant source pages;
- the original page image (and, later, precise image crops);
- document and page metadata;
- a grounded answer with references to the evidence;
- optional structured chart/table extraction and arithmetic verification.

**Core product principle:** retrieval identifies evidence; the multimodal model interprets it; deterministic tools verify calculations. Do not pretend that visual retrieval alone guarantees correct extraction.

## 2. Target users and use cases

Initial target users:
- engineers reviewing technical reports, diagrams, and specifications;
- analysts reviewing financial reports and charts;
- teams with collections of PDFs that are difficult to search using plain text.

MVP use cases:
1. Find the page containing a particular chart, table, or diagram.
2. Ask a question whose answer is visible on a PDF page.
3. Inspect the original retrieved page and its citation.
4. Compare evidence from multiple pages/documents.
5. Extract a small set of chart/table values into structured JSON and run calculations on those values.

Out of scope for the MVP:
- autonomous agents that take external business actions;
- guaranteed extraction from every chart type;
- handwriting recognition as a primary feature;
- CAD/BIM or blueprint geometry understanding;
- document editing;
- multi-tenant enterprise permissions and billing;
- automatic production deployment or cloud hosting;
- arbitrary non-PDF ingestion beyond a clean extension point.

## 3. MVP success criteria

The MVP is complete when a developer can run the stack locally, ingest a PDF, search it visually, inspect the retrieved evidence, and call the same functionality through MCP.

Acceptance criteria:
- A PDF can be uploaded and ingested asynchronously.
- Each page is rendered to an image with stable document/page identifiers.
- A visual embedding model can encode pages and queries.
- Qdrant stores page-level multivector representations and metadata.
- Search returns ranked pages with document ID, page number, score, and image access.
- A REST endpoint can return the original rendered page image.
- MCP tools expose document listing, visual search, page retrieval, and metadata.
- A multimodal answer endpoint can answer from retrieved page images and cite page references.
- The UI shows the answer, source document, page number, and page preview.
- A small evaluation set measures retrieval quality and latency.
- Automated tests cover ingestion, retrieval, API contracts, and MCP tool behavior.
- No fabricated citations: if evidence is insufficient, the system must say so.

Suggested initial benchmark:
- 20–30 PDFs with varied layouts;
- 50–100 manually written questions;
- expected relevant document/page labels for each question;
- report Recall@5, MRR@10, answer citation accuracy, ingestion time, and query latency.
Do not claim a performance target before measuring on the chosen hardware and model.

## 4. User experience

### Primary workflow

1. User opens the web application.
2. User uploads one or more PDFs.
3. The ingestion status changes through `queued`, `processing`, `ready`, or `failed`.
4. User asks a question in the search interface.
5. The backend retrieves candidate pages from Qdrant.
6. The answer service sends selected page images and the question to a configured vision-capable LLM.
7. The UI displays the answer with clickable page citations and page previews.
8. User can open the original page image to verify the answer.

### Required UI screens

**A. Documents**
- upload PDF;
- list documents;
- show filename, page count, status, created time, and error state;
- delete document and its indexed vectors/images.

**B. Search**
- question input;
- top-k control with a sensible default;
- answer area;
- evidence/source panel;
- retrieved page thumbnails and relevance scores;
- clear insufficient-evidence state.

**C. Document detail**
- document metadata;
- page list or page selector;
- page image viewer;
- ingestion status and failure reason.

**D. Settings (minimal)**
- show configured embedding model and answer model names;
- show whether MCP is enabled;
- do not expose secrets in the browser.

## 5. Architecture

```text
                 ┌──────────────────────────┐
                 │ React + TypeScript UI    │
                 └────────────┬─────────────┘
                              │ REST
                 ┌────────────▼─────────────┐
                 │ FastAPI application      │
                 │ documents / search / QA  │
                 └──────┬───────────┬───────┘
                        │           │
              ┌─────────▼───┐   ┌───▼────────────────┐
              │ Ingestion   │   │ Retrieval / Answer │
              │ worker      │   │ orchestration      │
              └──────┬──────┘   └───┬────────────────┘
                     │              │
          ┌──────────▼─────┐   ┌────▼──────────────┐
          │ PDF renderer   │   │ Qdrant            │
          │ + visual model │   │ multivector index │
          └──────┬─────────┘   └────┬──────────────┘
                 │                 │
          ┌──────▼─────────────────▼─────┐
          │ File storage + metadata DB   │
          │ local volume + PostgreSQL    │
          └──────────────────────────────┘

          ┌──────────────────────────────┐
          │ MCP server                   │
          │ search / get page / metadata │
          └──────────────┬───────────────┘
                         │
                  External AI clients
```

### Design rules

- Keep retrieval, storage, model providers, REST, and MCP behind explicit interfaces.
- The MCP server must call the same application/service layer as REST; do not duplicate business logic.
- Keep original PDFs and rendered page images. Vector payloads should store identifiers and metadata, not large image blobs.
- Store images in local filesystem storage for MVP behind an `ObjectStorage` interface so S3/MinIO can be added later.
- Store document/job metadata in PostgreSQL. Qdrant is the vector index, not the source of truth for document lifecycle.
- Use asynchronous ingestion; never render and embed a large PDF inside the upload request.
- Make ingestion idempotent. Re-uploading the same content should not create duplicate page records.
- Never send user documents to an LLM unless the user invokes answer/extraction functionality and the configured provider is enabled.
- Do not log document contents, API keys, or full page images.

## 6. Recommended technology stack

| Layer | MVP choice | Notes |
|---|---|---|
| Backend | Python 3.11+ / FastAPI | Typed service layer and REST |
| MCP | FastMCP | Separate MCP entry point, shared services |
| Visual retrieval | ColPali or ColQwen adapter | Start with one supported model |
| Vector DB | Qdrant | Multi-vector page representations |
| PDF rendering | PyMuPDF | Render pages consistently |
| Metadata DB | PostgreSQL | Documents, pages, ingestion jobs |
| Job queue | Redis + RQ or Celery | Choose one; keep MVP simple |
| File storage | Local filesystem volume | Behind storage abstraction |
| Frontend | React + TypeScript | Vite is sufficient |
| UI styling | Tailwind CSS | Keep components accessible |
| Answer model | Provider adapter for a vision-capable model | Gemini/Claude or another compatible provider |
| Numeric verification | Restricted Python calculation service | No arbitrary shell execution |
| Deployment | Docker Compose | API, worker, DB, Qdrant, Redis, frontend |

**Model strategy:** use an adapter interface. Do not hardwire the whole system to one model vendor. The MVP only needs one working visual embedding model and one working vision answer provider. Additional model choices can follow after end-to-end functionality works.

**Hardware note:** visual embedding models can be memory- and GPU-intensive. Support a configurable device (`cuda` or `cpu`) and batch size. CPU mode may be slow; document that limitation rather than hiding it.

## 7. Data model

Minimum entities:

### Document
- `id` (UUID)
- `filename`
- `content_sha256`
- `mime_type`
- `file_size_bytes`
- `page_count`
- `status`: `queued | processing | ready | failed`
- `error_message` (nullable)
- `created_at`, `updated_at`

### Page
- `id` (UUID)
- `document_id`
- `page_number` (1-based)
- `image_path`
- `width`, `height`
- `visual_index_status`
- optional `text_content` / OCR text (nullable; not required for visual retrieval)
- `created_at`

### IngestionJob
- `id`
- `document_id`
- `status`
- `progress_current`
- `progress_total`
- `error_message`
- `started_at`, `finished_at`

### Search result (response object)
- `document_id`
- `filename`
- `page_id`
- `page_number`
- `score`
- `image_url` or authenticated image route
- optional `matched_text`
- `retrieval_method`

Do not expose local filesystem paths to API clients.

## 8. REST API contract

Suggested endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/documents` | Upload PDF and create ingestion job |
| `GET` | `/api/v1/documents` | List documents |
| `GET` | `/api/v1/documents/{id}` | Document details/status |
| `DELETE` | `/api/v1/documents/{id}` | Delete document, pages, vectors, and files |
| `GET` | `/api/v1/jobs/{id}` | Ingestion progress |
| `POST` | `/api/v1/search` | Visual page retrieval |
| `GET` | `/api/v1/pages/{id}` | Page metadata |
| `GET` | `/api/v1/pages/{id}/image` | Rendered page image |
| `POST` | `/api/v1/answer` | Retrieve evidence and generate grounded answer |
| `GET` | `/health/live` | Liveness |
| `GET` | `/health/ready` | Dependency readiness |

Example search request:

```json
{
  "query": "Find the chart showing annual energy production",
  "limit": 5,
  "document_ids": []
}
```

Example search response:

```json
{
  "query": "Find the chart showing annual energy production",
  "results": [
    {
      "document_id": "uuid",
      "filename": "annual-report.pdf",
      "page_id": "uuid",
      "page_number": 18,
      "score": 0.82,
      "image_url": "/api/v1/pages/uuid/image",
      "retrieval_method": "visual"
    }
  ]
}
```

Scores are model/index-specific and must not be presented as calibrated probabilities.

## 9. MCP interface

Implement an MCP server that uses the shared application services.

Required tools:

### `list_documents`
Input: optional status filter and pagination.  
Output: document IDs, filenames, page counts, and statuses.

### `search_documents`
Input:
- `query` (required);
- `limit` (optional, default 5, bounded);
- `document_ids` (optional filter).

Output:
- ranked page references;
- document filename and page number;
- retrieval score;
- a stable page identifier;
- a resource URI or image retrieval reference.

### `get_page`
Input: `page_id`.  
Output: page metadata and a reference to the rendered image.

### `get_document_metadata`
Input: `document_id`.  
Output: document metadata and ingestion status.

### `verify_calculation`
Input: a constrained expression or structured operation and numeric inputs.  
Output: calculated result and calculation trace.

For image delivery, use MCP image content or a documented resource mechanism supported by the MCP client. Do not assume every MCP host renders image content identically. Keep the REST image endpoint available as a fallback.

Optional after the core tools work:
- `extract_chart_data`;
- `compare_pages`;
- `get_region`.

## 10. Grounded answer behavior

The answer service must:
1. retrieve candidate pages;
2. select a small evidence set within model context limits;
3. provide the original page images and a strict instruction to answer only from those images;
4. require structured citations (`document_id`, filename, page number);
5. validate that every citation refers to a retrieved page;
6. return an explicit insufficient-evidence response when the page does not support an answer.

Never fabricate page numbers, values, chart labels, or document names.

For numeric extraction:
- return values with units and labels;
- preserve the source page reference;
- represent unreadable/ambiguous values as unknown, not guessed;
- use deterministic Python only to verify calculations derived from extracted values;
- show the formula and inputs used in a verification result.

## 11. Security and reliability requirements

MVP minimum:
- PDF-only uploads; validate MIME type and file signature.
- Configurable maximum upload size and page count.
- Generate internal filenames; do not trust uploaded paths.
- Protect against path traversal and malformed PDFs.
- Apply request timeouts and bounded concurrency.
- Restrict calculation operations to safe arithmetic/approved functions; no `eval`, shell, or arbitrary Python execution.
- Keep secrets in environment variables.
- Never return secrets or internal paths.
- Add deletion that removes source files, page images, metadata, and vectors.
- Add structured logs with request/job IDs, not document contents.
- Make failed jobs retryable.
- Add basic rate limits if exposed beyond localhost.

## 12. Evaluation plan

Create a small, versioned evaluation dataset. Each item should include:
- question;
- document identifier;
- expected relevant page(s);
- question type (`chart`, `table`, `diagram`, `text`, `cross-page`);
- optional expected answer facts;
- expected citation(s).

Compare:
1. visual-only retrieval;
2. text-only retrieval (where OCR/text extraction is available);
3. hybrid retrieval.

Metrics:
- Recall@1, Recall@5, Recall@10;
- MRR@10;
- page citation precision;
- answer factuality judged against evidence;
- abstention quality for unanswerable questions;
- p50/p95 query latency;
- ingestion time per page;
- storage footprint per page.

Do not use answer-model fluency as a proxy for retrieval quality. Keep retrieval and answer evaluation separate.

## 13. Repository structure

Suggested monorepo:

```text
visurag/
├── AGENTS.md
├── README.md
├── .env.example
├── docker-compose.yml
├── backend/
│   ├── pyproject.toml
│   ├── src/visurag/
│   │   ├── api/
│   │   ├── application/
│   │   ├── domain/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   ├── embeddings/
│   │   ├── answer/
│   │   ├── mcp/
│   │   ├── storage/
│   │   ├── database/
│   │   └── config.py
│   └── tests/
├── frontend/
│   ├── package.json
│   └── src/
├── evals/
│   ├── README.md
│   └── dataset.example.jsonl
├── scripts/
└── data/                 # gitignored runtime data
```

Keep provider-specific code in adapters. Domain and application services should not import FastAPI, Qdrant clients, or vendor SDKs directly.

## 14. Implementation milestones

### Milestone 0 — Repository foundation
- Create monorepo and development instructions.
- Add config validation and `.env.example`.
- Add Docker Compose for PostgreSQL, Qdrant, Redis, backend, worker, and frontend.
- Add health endpoints and CI checks.
- Verify clean startup.

### Milestone 1 — PDF ingestion
- Upload and validate PDFs.
- Render pages using PyMuPDF.
- Persist document/page/job metadata.
- Store page images locally.
- Add asynchronous job processing and progress.
- Add deletion and retry behavior.

### Milestone 2 — Visual indexing and retrieval
- Implement visual model adapter.
- Batch-embed rendered pages.
- Store multivectors and payload metadata in Qdrant.
- Implement visual query encoding and page retrieval.
- Return stable ranked results.
- Add retrieval tests and a tiny evaluation set.

### Milestone 3 — REST and UI
- Implement document, job, page, and search endpoints.
- Build document upload/list/status UI.
- Build search page with result previews.
- Build page viewer and source navigation.

### Milestone 4 — MCP
- Implement the five required tools.
- Reuse the same application services as REST.
- Test tool schemas and outputs.
- Verify with at least one MCP client.

### Milestone 5 — Grounded multimodal answers
- Add vision-model provider adapter.
- Pass retrieved page images to the model.
- Validate citations against retrieved evidence.
- Implement abstention behavior.
- Add a small set of end-to-end tests.

### Milestone 6 — Evaluation and polish
- Compare visual-only, text-only, and hybrid retrieval.
- Add latency and ingestion metrics.
- Add calculation verification with safe operations.
- Document limitations, hardware requirements, and demo workflow.

## 15. Definition of done

The MVP is done when:
- `docker compose up --build` starts the application and dependencies;
- a user can upload a PDF and see ingestion progress;
- a visual search returns ranked pages;
- page previews can be opened;
- a grounded answer can cite its source pages;
- MCP clients can search and retrieve page references;
- tests and lint/type checks pass;
- the README documents setup, configuration, model requirements, and known limitations;
- the evaluation report contains actual measured results, not invented claims.

## 16. Explicit engineering decisions

- Start with page-level visual retrieval. Do not block the MVP on precise crop localization.
- Start with one visual embedding model. Keep the adapter replaceable.
- Keep OCR/text retrieval optional but architecturally supported; add hybrid ranking after the visual baseline works.
- Use one queue technology, not multiple.
- Use local file storage first; preserve an interface for object storage.
- Do not build autonomous agents into the MVP. VisuRAG is an infrastructure tool that agents can consume.
- Do not add chart extraction until retrieval, page delivery, and grounded citations work end-to-end.
