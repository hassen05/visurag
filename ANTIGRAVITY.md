# VisuRAG — Antigravity Build Brief

You are the lead engineer implementing **VisuRAG**, an MCP-native visual document retrieval and intelligence server.

Your job is to build a working, tested product in small verified increments. Treat `MVP.md` as the product and acceptance specification and `AGENTS.md` as the repository-wide engineering rules. Do not silently change the product scope.

## Product objective

Build a self-hostable application that ingests PDF documents, indexes rendered pages using a visual document retrieval model (ColPali/ColQwen through an adapter), retrieves relevant pages, displays page evidence in a web UI, and exposes the same capabilities through REST and MCP.

The core user journey is:

1. Upload a PDF.
2. See ingestion status and page count.
3. Ask a question about the document collection.
4. Retrieve relevant page images.
5. Inspect source pages and citations.
6. Optionally generate a grounded answer using a vision-capable LLM.
7. Use the retrieval tools from an external MCP client.

## Mandatory working style

- First inspect the existing repository. Do not overwrite or reorganize existing work without understanding it.
- Read `MVP.md` and `AGENTS.md` before implementation.
- If the repository is empty, create the monorepo structure from `MVP.md`.
- Work milestone by milestone. Do not attempt to generate the entire application in one huge pass.
- Before editing, state a concise implementation plan and identify files to create/change.
- Implement the smallest complete vertical slice, then run tests and relevant checks.
- After each milestone, report what works, commands run, test results, known limitations, and the next milestone.
- Do not claim a feature works unless you have run it or clearly label it unverified.
- Prefer simple, explicit code over clever abstractions.
- Ask a question only when a decision is genuinely blocking. Otherwise use the defaults in this brief and document the choice.

## Architecture constraints

- Backend: Python 3.11+ and FastAPI.
- MCP: FastMCP.
- Visual retrieval: implement an adapter for one selected model first (ColPali or ColQwen); keep model selection configurable.
- Vector store: Qdrant with multivector support.
- PDF rendering: PyMuPDF.
- Metadata: PostgreSQL.
- Async jobs: Redis with one queue implementation (RQ or Celery; choose one and explain briefly).
- Frontend: React + TypeScript, preferably Vite.
- Local deployment: Docker Compose.
- Use local filesystem storage for the first version behind an interface.
- Use a vision-capable model through a provider adapter for grounded answering.
- Keep all secrets in environment variables and provide `.env.example`.

The MCP server and REST API must call shared application services. Never duplicate business logic in MCP handlers.

## Required implementation order

### Phase 0 — Inspect and scaffold
1. Inspect repository files and existing git state.
2. Summarize what already exists.
3. Create or adapt the monorepo structure.
4. Add configuration validation, `.env.example`, Docker Compose, health endpoints, README skeleton, and basic CI/test commands.
5. Verify containers and health checks where the environment permits.

### Phase 1 — PDF ingestion
1. Implement PDF upload validation.
2. Reject non-PDF files and malformed PDFs with useful errors.
3. Render pages using PyMuPDF.
4. Persist document, page, and ingestion-job metadata.
5. Store rendered page images with stable identifiers.
6. Process jobs asynchronously and expose progress.
7. Implement retry and complete deletion.
8. Add unit/integration tests.

Do not start visual model integration until ingestion and page image retrieval are reliable.

### Phase 2 — Visual embeddings and Qdrant
1. Define a `VisualEmbeddingProvider` interface.
2. Implement one provider adapter for ColPali or ColQwen.
3. Add configurable device and batch size.
4. Generate page multivectors in batches.
5. Store vectors and minimal metadata in Qdrant.
6. Implement query embedding and multivector retrieval.
7. Return document ID, page ID, page number, score, and retrieval method.
8. Add tests using a mock embedding provider so the test suite does not require a GPU or download model weights.

Never pretend a mock provider is real visual retrieval. Clearly label mock/demo mode.

### Phase 3 — REST API and frontend
Implement the endpoints in `MVP.md`:
- upload/list/get/delete documents;
- job status;
- visual search;
- page metadata and page image;
- grounded answer endpoint (it may initially return a clear “provider not configured” response).

Build:
- Documents screen;
- Search screen;
- Page viewer;
- ingestion status and error states.

The UI should be clean, restrained, responsive, and usable. Prioritize source evidence and page previews over decorative dashboard widgets.

### Phase 4 — MCP
Implement:
- `list_documents`
- `search_documents`
- `get_page`
- `get_document_metadata`
- `verify_calculation`

Use the same service layer as REST. Define strict input/output schemas, bounded limits, clear error messages, and stable identifiers. For page images, use supported MCP image/resource content where available and retain REST image URLs as a fallback.

Test tool registration and invocation. Include instructions for connecting a local MCP client.

### Phase 5 — Grounded multimodal answers
1. Define a `VisionAnswerProvider` interface.
2. Implement one provider.
3. Pass only selected retrieved page images and the user's question.
4. Require structured answer and citations.
5. Validate every citation against the retrieved page set.
6. Return “insufficient evidence” when the answer is not supported.
7. Do not fabricate values, labels, page numbers, or source names.

### Phase 6 — Evaluation and polish
- Add a versioned evaluation dataset format.
- Measure Recall@1/5/10 and MRR@10 separately from answer quality.
- Measure citation validity and abstention behavior.
- Record ingestion time/page, query latency, and index size.
- Compare visual-only and hybrid retrieval when text retrieval is implemented.
- Document GPU/CPU requirements and limitations.

## Quality gates

Run the checks that exist in the repository after each meaningful change. At minimum, establish and maintain:
- backend formatting and linting;
- backend unit tests;
- frontend lint/typecheck/build;
- API integration tests;
- MCP tool tests;
- Docker Compose configuration validation.

Do not suppress warnings broadly or weaken tests just to get a green result. If a check cannot run because a dependency, GPU, or external API key is unavailable, state that explicitly and test the relevant boundary with a mock.

## Important technical safeguards

- Do not store page image bytes in Qdrant payloads.
- Do not expose local filesystem paths in API responses.
- Do not run embedding or PDF rendering inside the upload request.
- Make ingestion idempotent and retryable.
- Enforce upload size/page-count limits.
- Use generated storage names; prevent path traversal.
- Never use `eval`, shell execution, or arbitrary Python execution for calculation verification.
- Python verification checks arithmetic, not whether the model interpreted a chart correctly.
- Treat retrieval scores as ranking scores, not calibrated confidence probabilities.
- Do not claim ColPali/ColQwen can directly localize exact chart regions. MVP retrieval is page-level; region localization is a later feature.
- Avoid adding OCR/text hybrid retrieval until the visual baseline works, but keep interfaces extensible for it.
- Avoid implementing autonomous agent loops in this project. VisuRAG is a reliable retrieval service that agents can call.

## First response expected from you

Before changing files:
1. Inspect the repository.
2. Read `MVP.md` and `AGENTS.md`.
3. Report the current repository state.
4. Propose the Phase 0 plan and exact files you intend to create or modify.
5. Then implement Phase 0 only and verify it.

Do not jump ahead to later phases without completing and checking the current phase.
