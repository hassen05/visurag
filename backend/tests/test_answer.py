"""Tests for VisionAnswerProvider adapters, Gemini httpx client, and AnswerService."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from visurag.answer import (
    GeminiVisionAnswerProvider,
    MockVisionAnswerProvider,
    UnconfiguredVisionAnswerProvider,
    create_answer_provider,
)
from visurag.api.app import create_app
from visurag.application.answer import AnswerService
from visurag.application.documents import DocumentService, IngestionService
from visurag.application.health import HealthService
from visurag.application.search import SearchService
from visurag.config import Settings
from visurag.database.memory import InMemoryMetadataRepository
from visurag.domain.errors import AnswerProviderError
from visurag.domain.models import (
    AnswerEvidencePage,
    AnswerStatus,
    ProviderAnswerOutput,
    RawCitation,
)
from visurag.embeddings.mock import MockVisualEmbeddingProvider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage import LocalFileStorage


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page(width=320, height=240)
            page.insert_text((30, 60), text, fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


class _ScriptedAnswerProvider:
    """Test double that records received evidence pages and returns a scripted response."""

    def __init__(self, output: ProviderAnswerOutput) -> None:
        self._output = output
        self.calls: list[tuple[str, list[AnswerEvidencePage]]] = []

    @property
    def provider_name(self) -> str:
        return "scripted"

    @property
    def model_name(self) -> str | None:
        return "scripted-v1"

    @property
    def is_configured(self) -> bool:
        return True

    @property
    def is_mock(self) -> bool:
        return True

    def generate_answer(
        self,
        *,
        query: str,
        evidence_pages: Sequence[AnswerEvidencePage],
    ) -> ProviderAnswerOutput:
        self.calls.append((query, list(evidence_pages)))
        return self._output


def _setup_ingested_services(
    tmp_path: Path,
    page_texts: list[str],
) -> tuple[DocumentService, SearchService, list]:
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(tmp_path / "storage")
    renderer = PyMuPdfRenderer()
    emb_provider = MockVisualEmbeddingProvider()
    vector_store = QdrantVectorStore(
        collection_name="test_answer_svc",
        client=QdrantClient(":memory:"),
    )
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=emb_provider,
        vector_store=vector_store,
        render_dpi=96,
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
    pages = []
    if page_texts:
        uploaded = doc_service.upload_document(
            filename="energy-report.pdf",
            content_type="application/pdf",
            data=_make_pdf(page_texts),
        )
        pages = repo.list_pages(uploaded.document.id)
    return doc_service, search_service, pages


def test_answer_service_validates_citations_and_caps_evidence_pages(tmp_path: Path) -> None:
    doc_service, search_service, pages = _setup_ingested_services(
        tmp_path,
        ["Page 1 Solar 120 GWh", "Page 2 Wind 210 GWh", "Page 3 Hydro 95 GWh"],
    )
    # Determine which page ranks first under mock search so we cite a retrieved page
    top_results = search_service.search(query="solar energy output", limit=3).results
    top_page = top_results[0]

    provider = _ScriptedAnswerProvider(
        ProviderAnswerOutput(
            sufficient_evidence=True,
            answer="Solar output is 120 GWh.",
            citations=[
                RawCitation(
                    page_id=str(top_page.page_id),
                    document_id=str(top_page.document_id),
                    filename="ignored-model-filename.pdf",
                    page_number=top_page.page_number,
                )
            ],
        )
    )
    service = AnswerService(
        search_service=search_service,
        document_service=doc_service,
        answer_provider=provider,
        max_evidence_pages=2,
    )

    result = service.answer(query="solar energy output", limit=3)
    assert result.status == AnswerStatus.ANSWERED
    assert result.answer == "Solar output is 120 GWh."
    # Only top 2 pages passed to vision model despite 3 retrieved
    assert len(provider.calls) == 1
    assert len(provider.calls[0][1]) == 2
    # Canonical filename preserved from metadata repository (never model-invented filename)
    assert len(result.citations) == 1
    assert result.citations[0].page_id == top_page.page_id
    assert result.citations[0].filename == "energy-report.pdf"
    assert len(pages) == 3


@pytest.mark.parametrize(
    "bad_citations",
    [
        [],  # Missing citations
        [RawCitation(page_id=str(uuid4()), page_number=1)],  # Fabricated page_id
        [RawCitation(page_id="not-a-uuid", page_number=1)],  # Invalid UUID
    ],
)
def test_answer_service_abstains_on_missing_or_fabricated_citations(
    tmp_path: Path,
    bad_citations: list[RawCitation],
) -> None:
    doc_service, search_service, _pages = _setup_ingested_services(tmp_path, ["Page 1"])
    provider = _ScriptedAnswerProvider(
        ProviderAnswerOutput(
            sufficient_evidence=True,
            answer="Fabricated claim without valid citation.",
            citations=bad_citations,
        )
    )
    service = AnswerService(
        search_service=search_service,
        document_service=doc_service,
        answer_provider=provider,
    )

    result = service.answer(query="What is the revenue?", limit=1)
    assert result.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.answer is None
    assert result.citations == []
    assert result.message is not None


def test_answer_service_rejects_mismatched_page_number_citation(tmp_path: Path) -> None:
    doc_service, search_service, pages = _setup_ingested_services(tmp_path, ["Page 1"])
    real_page = pages[0]
    provider = _ScriptedAnswerProvider(
        ProviderAnswerOutput(
            sufficient_evidence=True,
            answer="Claim citing wrong page number.",
            citations=[
                RawCitation(
                    page_id=str(real_page.id),
                    document_id=str(real_page.document_id),
                    page_number=99,
                )
            ],
        )
    )
    service = AnswerService(
        search_service=search_service,
        document_service=doc_service,
        answer_provider=provider,
    )

    result = service.answer(query="What is on page 99?", limit=1)
    assert result.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.answer is None
    assert result.citations == []


def test_answer_service_does_not_call_provider_when_no_evidence_or_unconfigured(
    tmp_path: Path,
) -> None:
    # 1. Empty index -> insufficient_evidence without calling provider
    doc_service, search_service, _ = _setup_ingested_services(tmp_path / "empty", [])
    provider = _ScriptedAnswerProvider(
        ProviderAnswerOutput(sufficient_evidence=True, answer="Should not run", citations=[])
    )
    svc = AnswerService(
        search_service=search_service,
        document_service=doc_service,
        answer_provider=provider,
    )
    res_empty = svc.answer(query="Any question")
    assert res_empty.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert provider.calls == []

    # 2. Unconfigured provider -> provider_not_configured with evidence preserved
    doc_svc2, search_svc2, _ = _setup_ingested_services(tmp_path / "unconf", ["Page 1"])
    svc2 = AnswerService(
        search_service=search_svc2,
        document_service=doc_svc2,
        answer_provider=UnconfiguredVisionAnswerProvider(),
    )
    res_unconf = svc2.answer(query="Any question")
    assert res_unconf.status == AnswerStatus.PROVIDER_NOT_CONFIGURED
    assert len(res_unconf.evidence) == 1


def test_gemini_provider_sends_header_auth_images_and_parses_structured_json() -> None:
    doc_id = uuid4()
    page_id = uuid4()
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        model_json = json.dumps(
            {
                "sufficient_evidence": True,
                "answer": "Annual output is 420 GWh.",
                "citations": [
                    {
                        "page_id": str(page_id),
                        "document_id": str(doc_id),
                        "filename": "report.pdf",
                        "page_number": 2,
                    }
                ],
                "reason": "",
            }
        )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": model_json}]}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GeminiVisionAnswerProvider(
        api_key="secret-gemini-test-token",
        model_name="gemini-3.5-flash-lite",
        client=client,
    )

    output = provider.generate_answer(
        query="What is annual output?",
        evidence_pages=[
            AnswerEvidencePage(
                document_id=doc_id,
                filename="report.pdf",
                page_id=page_id,
                page_number=2,
                image_bytes=png_bytes,
            )
        ],
    )

    assert "secret-gemini-test-token" not in str(captured["url"])
    assert captured["headers"]["x-goog-api-key"] == "secret-gemini-test-token"
    body = captured["body"]
    assert isinstance(body, dict)
    parts = body["contents"][0]["parts"]
    inline_parts = [p["inline_data"] for p in parts if "inline_data" in p]
    assert len(inline_parts) == 1
    assert base64.b64decode(inline_parts[0]["data"]) == png_bytes

    assert output.sufficient_evidence is True
    assert output.answer == "Annual output is 420 GWh."
    assert len(output.citations) == 1
    assert output.citations[0].page_id == str(page_id)
    assert output.citations[0].page_number == 2


def test_gemini_provider_errors_never_leak_api_key() -> None:
    secret = "secret-gemini-key-should-never-leak"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"Invalid key {secret}"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GeminiVisionAnswerProvider(api_key=secret, client=client)

    with pytest.raises(AnswerProviderError) as exc_info:
        provider.generate_answer(
            query="Test",
            evidence_pages=[
                AnswerEvidencePage(
                    document_id=uuid4(),
                    filename="a.pdf",
                    page_id=uuid4(),
                    page_number=1,
                    image_bytes=b"\x89PNG\r\n\x1a\n",
                )
            ],
        )
    assert secret not in str(exc_info.value)


def test_answer_provider_factory_selection() -> None:
    assert isinstance(
        create_answer_provider(Settings(_env_file=None, answer_provider="none")),
        UnconfiguredVisionAnswerProvider,
    )
    assert isinstance(
        create_answer_provider(Settings(_env_file=None, answer_provider="mock")),
        MockVisionAnswerProvider,
    )
    gemini_no_key = create_answer_provider(
        Settings(_env_file=None, answer_provider="gemini", answer_api_key="")
    )
    assert gemini_no_key.is_configured is False
    gemini_with_key = create_answer_provider(
        Settings(
            _env_file=None,
            answer_provider="gemini",
            answer_model="gemini-3.5-flash-lite",
            answer_api_key="test-key",
        )
    )
    assert isinstance(gemini_with_key, GeminiVisionAnswerProvider)
    assert gemini_with_key.is_configured is True


def test_answer_rest_endpoint_e2e_with_mock_provider(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        env="test",
        storage_root=tmp_path / "storage",
        answer_provider="mock",
        pdf_render_dpi=96,
    )
    doc_service, search_service, _ = _setup_ingested_services(tmp_path, ["Revenue 2026: $42M"])
    answer_service = AnswerService(
        search_service=search_service,
        document_service=doc_service,
        answer_provider=MockVisionAnswerProvider(),
        max_evidence_pages=4,
    )
    app = create_app(
        settings=settings,
        health_service=HealthService(probes=[]),
        document_service=doc_service,
        search_service=search_service,
        answer_service=answer_service,
    )
    client = TestClient(app)

    answered = client.post("/api/v1/answer", json={"query": "What is revenue?", "limit": 3})
    assert answered.status_code == 200
    body = answered.json()
    assert body["status"] == "answered"
    assert body["answer"] is not None
    assert len(body["citations"]) == 1
    assert body["citations"][0]["filename"] == "energy-report.pdf"

    abstained = client.post("/api/v1/answer", json={"query": "unanswerable question", "limit": 3})
    assert abstained.status_code == 200
    assert abstained.json()["status"] == "insufficient_evidence"
    assert abstained.json()["answer"] is None
    assert abstained.json()["citations"] == []
