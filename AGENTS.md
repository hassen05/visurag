# AGENTS.md — VisuRAG Repository Instructions

These instructions apply to all AI coding agents and contributors working in this repository.

## 1. Source of truth

- `MVP.md` is the product scope, architecture, API/MCP contract, milestones, and acceptance criteria.
- `ANTIGRAVITY.md` is the implementation workflow brief for Antigravity.
- This file defines engineering rules that apply across the repository.
- If instructions conflict, preserve security and data integrity first, then follow `MVP.md`. Explain any necessary deviation in the implementation summary.

## 2. General engineering principles

- Build small, complete, testable increments.
- Inspect before editing. Preserve existing working code unless a change is required.
- Do not rewrite large sections or introduce broad refactors without a concrete reason.
- Keep modules cohesive and interfaces explicit.
- Prefer typed models, clear errors, and deterministic behavior.
- Avoid unnecessary abstractions and dependencies.
- Do not hardcode provider credentials, machine-specific paths, or environment assumptions.
- Do not claim tests, commands, or manual checks passed unless they were actually run.

## 3. Architecture boundaries

- Domain logic must not depend directly on FastAPI, Qdrant SDKs, model vendor SDKs, or MCP transport objects.
- Put infrastructure-specific code behind adapters/interfaces.
- REST and MCP must share the same application/service layer.
- Qdrant is the retrieval index, not the source of truth for document/job lifecycle.
- PostgreSQL stores document, page, and job metadata.
- Original PDFs and rendered page images live in file storage, not in vector payloads.
- Keep provider/model selection configurable.
- Keep the visual embedding provider replaceable.
- Keep the vision answer provider replaceable.
- Do not introduce multiple queue systems. Choose one and document the decision.

## 4. Data and ingestion rules

- Accept PDF files only in the MVP.
- Validate MIME type, file signature, size, and page count.
- Generate storage names internally; never trust user-supplied filenames as paths.
- Prevent path traversal.
- Ingestion must be asynchronous, idempotent, observable, and retryable.
- Preserve stable document and page identifiers.
- Page numbering exposed to users is 1-based.
- Deletion must remove metadata, vectors, source files, and rendered page images.
- Never expose internal filesystem paths in API or MCP responses.

## 5. Retrieval and answer rules

- Treat visual retrieval as page retrieval in the MVP.
- Do not claim exact region localization unless an implemented component actually provides bounding boxes/crops.
- Retrieval scores are ranking scores, not calibrated probabilities.
- Keep retrieval evaluation separate from answer-generation evaluation.
- Every generated answer citation must map to a page actually retrieved for that answer.
- If evidence is insufficient or ambiguous, abstain clearly.
- Never invent document names, page numbers, chart labels, values, or units.
- Preserve uncertainty in structured extraction; use `null`/unknown rather than guessing.
- Arithmetic verification validates calculations on supplied values. It does not validate that the values were correctly read from the chart.

## 6. Security rules

- Secrets belong in environment variables and must never be committed.
- Keep `.env` files out of version control; commit `.env.example` with placeholders only.
- Never log API keys, full document text, or page image contents.
- Bound upload sizes, page counts, concurrency, timeouts, and query limits.
- Calculation tools must use a restricted operation schema or safe arithmetic parser. Never use `eval`, `exec`, shell commands, or arbitrary Python execution.
- Do not add automatic external actions or autonomous production changes to the MVP.
- Return safe, actionable errors without leaking stack traces or internal paths to clients.

## 7. Testing expectations

- Add tests with each feature; do not postpone all tests until the end.
- Use mock embedding/LLM providers for deterministic tests.
- Keep tests runnable without a GPU or paid model API.
- Clearly distinguish mocked behavior from real model integration.
- Test failure paths: malformed PDFs, duplicate ingestion, provider errors, missing documents/pages, deletion, and insufficient evidence.
- Test MCP schemas and tool invocation.
- Run backend tests/lint/format and frontend typecheck/lint/build when relevant.
- Do not weaken assertions to make a failing test pass.

## 8. Frontend expectations

- Prioritize clear document status, search results, page previews, and citations.
- Include loading, empty, error, and insufficient-evidence states.
- Do not display fake data as if it were real.
- Do not expose secrets or internal storage paths.
- Keep the interface responsive and accessible.

## 9. Dependency and scope control

- Add a dependency only when it is needed and explain why.
- Avoid adding a framework for a problem that a small module can solve.
- Do not add autonomous planning/agent loops to VisuRAG. External agents consume VisuRAG through MCP.
- Do not add billing, multi-tenant enterprise permissions, or cloud hosting to the MVP.
- Do not add chart extraction before page-level retrieval and evidence display work end-to-end.

## 10. Completion report

At the end of each milestone, report:
1. What was implemented.
2. Files created or changed.
3. Commands and tests actually run.
4. Pass/fail results.
5. Known limitations and unverified behavior.
6. The next recommended milestone.

Keep the report factual and concise.
