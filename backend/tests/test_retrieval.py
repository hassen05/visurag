"""Tests for Qdrant multivector storage, MaxSim store, indexing, SearchService, and metrics."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import pymupdf
import pytest
from qdrant_client import QdrantClient

from visurag.application.documents import DocumentService, IngestionService
from visurag.application.search import SearchService
from visurag.database.memory import InMemoryMetadataRepository
from visurag.domain.errors import EmbeddingProviderError, ValidationError
from visurag.domain.models import (
    DocumentStatus,
    JobStatus,
    MultiVector,
    PageVectorRecord,
    RetrievalMethod,
    VisualIndexStatus,
)
from visurag.embeddings.mock import MockVisualEmbeddingProvider
from visurag.ingestion.queue import InMemoryJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.memory import InMemoryVectorStore
from visurag.retrieval.metrics import (
    recall_at_k,
    reciprocal_rank_at_k,
    summarize_retrieval_metrics,
)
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


class _ControlledVectorProvider:
    """Test-only deterministic provider recording batch calls with orthogonal page embeddings."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.batch_sizes: list[int] = []
        self._page_counter = 0

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "controlled-test-provider"

    @property
    def embedding_dim(self) -> int:
        return 4

    @property
    def is_mock(self) -> bool:
        return True

    def embed_pages(self, page_images: Sequence[bytes]) -> list[MultiVector]:
        if self.should_fail:
            raise EmbeddingProviderError("Simulated visual model failure.")
        self.batch_sizes.append(len(page_images))
        outputs: list[MultiVector] = []
        for _ in page_images:
            axis = self._page_counter % 4
            vec = [1.0 if i == axis else 0.0 for i in range(4)]
            outputs.append([vec, vec])
            self._page_counter += 1
        return outputs

    def embed_query(self, query: str) -> MultiVector:
        # Map query tokens "axis0".."axis3" to orthogonal unit axes
        for idx in range(4):
            if f"axis{idx}" in query.lower():
                vec = [1.0 if i == idx else 0.0 for i in range(4)]
                return [vec]
        return [[0.5, 0.5, 0.5, 0.5]]


def test_qdrant_vector_store_multivector_maxsim_payload_and_deletion() -> None:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(collection_name="test_visurag_pages", client=client)
    store.ensure_collection(vector_dim=4)
    # Idempotent second call
    store.ensure_collection(vector_dim=4)

    doc_a = uuid4()
    doc_b = uuid4()
    page_a1 = uuid4()
    page_a2 = uuid4()
    page_b1 = uuid4()

    store.upsert_page_vectors(
        [
            PageVectorRecord(
                page_id=page_a1,
                document_id=doc_a,
                page_number=1,
                vectors=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            ),
            PageVectorRecord(
                page_id=page_a2,
                document_id=doc_a,
                page_number=2,
                vectors=[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            ),
            PageVectorRecord(
                page_id=page_b1,
                document_id=doc_b,
                page_number=1,
                vectors=[[0.0, 0.0, 0.0, 1.0]],
            ),
        ]
    )

    # Verify Qdrant payload contains ONLY IDs and page_number (never image bytes or paths)
    stored = client.retrieve(
        collection_name="test_visurag_pages",
        ids=[str(page_a1)],
        with_payload=True,
    )
    assert len(stored) == 1
    assert set((stored[0].payload or {}).keys()) == {"document_id", "page_id", "page_number"}

    # Query aligned with axis 0 + axis 1 -> page_a1 must rank first
    matches = store.search(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        limit=3,
    )
    assert [m.page_id for m in matches[:1]] == [page_a1]
    assert matches[0].page_number == 1

    # Filter to doc_b only
    filtered = store.search([[0.0, 0.0, 0.0, 1.0]], limit=5, document_ids=[doc_b])
    assert [m.page_id for m in filtered] == [page_b1]

    # Delete doc_a removes its pages from Qdrant while preserving doc_b
    store.delete_document_vectors(doc_a)
    after_delete = store.search([[1.0, 0.0, 0.0, 0.0]], limit=5)
    assert [m.page_id for m in after_delete] == [page_b1]


def test_in_memory_vector_store_maxsim_and_filtering() -> None:
    store = InMemoryVectorStore()
    store.ensure_collection(vector_dim=3)
    doc_a = uuid4()
    doc_b = uuid4()
    p1, p2 = uuid4(), uuid4()

    store.upsert_page_vectors(
        [
            PageVectorRecord(
                page_id=p1, document_id=doc_a, page_number=1, vectors=[[1.0, 0.0, 0.0]]
            ),
            PageVectorRecord(
                page_id=p2, document_id=doc_b, page_number=1, vectors=[[0.0, 1.0, 0.0]]
            ),
        ]
    )

    matches = store.search([[0.0, 1.0, 0.0]], limit=2)
    assert [m.page_id for m in matches] == [p2, p1]

    filtered = store.search([[0.0, 1.0, 0.0]], limit=2, document_ids=[doc_a])
    assert [m.page_id for m in filtered] == [p1]

    store.delete_document_vectors(doc_b)
    assert [m.page_id for m in store.search([[0.0, 1.0, 0.0]], limit=2)] == [p1]


def test_ingestion_batch_embeds_and_search_service_ranks_correctly(tmp_path: Path) -> None:
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(tmp_path / "storage")
    renderer = PyMuPdfRenderer()
    provider = _ControlledVectorProvider()
    vector_store = QdrantVectorStore(
        collection_name="test_batch_index",
        client=QdrantClient(":memory:"),
    )

    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=provider,
        vector_store=vector_store,
        render_dpi=96,
        embedding_batch_size=2,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=False)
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
        default_limit=5,
        max_limit=10,
    )

    upload = docs.upload_document(
        filename="charts.pdf",
        content_type="application/pdf",
        data=_make_pdf(["Page 1", "Page 2", "Page 3"]),
    )
    queue.drain()

    # 3 pages with batch_size=2 -> two embedding batches [2, 1]
    assert provider.batch_sizes == [2, 1]
    detail = docs.get_document_detail(upload.document.id)
    assert detail.document.status == DocumentStatus.READY
    assert all(p.visual_index_status == VisualIndexStatus.INDEXED for p in detail.pages)

    # Page 2 corresponds to axis1 -> searching "axis1" ranks page 2 first
    output = search.search(query="axis1", limit=3)
    assert output.is_mock is True
    assert output.retrieval_method == RetrievalMethod.VISUAL_MOCK
    assert len(output.results) == 3
    assert output.results[0].page_number == 2
    assert output.results[0].filename == "charts.pdf"

    # Empty query and out-of-bounds limit rejected
    with pytest.raises(ValidationError):
        search.search(query="   ")
    with pytest.raises(ValidationError):
        search.search(query="axis1", limit=99)


def test_embedding_provider_failure_marks_pages_and_job_failed(tmp_path: Path) -> None:
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(tmp_path / "storage")
    renderer = PyMuPdfRenderer()
    failing_provider = _ControlledVectorProvider(should_fail=True)
    vector_store = InMemoryVectorStore()

    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=failing_provider,
        vector_store=vector_store,
        render_dpi=96,
        embedding_batch_size=2,
    )
    queue = InMemoryJobQueue(handler=ingestion.process_job, auto_run=False)
    docs = DocumentService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        job_queue=queue,
        vector_deleter=vector_store,
    )

    upload = docs.upload_document(
        filename="fail-embed.pdf",
        content_type="application/pdf",
        data=_make_pdf(["Page 1"]),
    )
    queue.drain()

    doc = docs.get_document(upload.document.id)
    job = docs.get_job(upload.job.id)
    pages = repo.list_pages(upload.document.id)
    assert doc.status == DocumentStatus.FAILED
    assert job.status == JobStatus.FAILED
    assert doc.error_message == "Simulated visual model failure."
    assert pages[0].visual_index_status == VisualIndexStatus.FAILED


def test_retrieval_metrics_calculations() -> None:
    assert recall_at_k([("d1", 2), ("d1", 1)], [("d1", 1)], k=1) == 0.0
    assert recall_at_k([("d1", 2), ("d1", 1)], [("d1", 1)], k=2) == 1.0
    assert reciprocal_rank_at_k([("d1", 2), ("d1", 1)], [("d1", 1)], k=10) == 0.5
    assert reciprocal_rank_at_k([("d1", 2)], [("d1", 1)], k=10) == 0.0

    summary = summarize_retrieval_metrics(
        [
            ([("d1", 1), ("d1", 2)], [("d1", 1)]),
            ([("d1", 3), ("d1", 4), ("d2", 2)], [("d2", 2)]),
        ]
    )
    assert summary.total_cases == 2
    assert summary.recall_at_1 == 0.5
    assert summary.recall_at_5 == 1.0
    assert summary.recall_at_10 == 1.0
    assert summary.mrr_at_10 == round((1.0 + 1.0 / 3.0) / 2.0, 4)


def test_mock_provider_with_qdrant_in_memory_smoke(tmp_path: Path) -> None:
    repo = InMemoryMetadataRepository()
    storage = LocalFileStorage(tmp_path / "storage")
    renderer = PyMuPdfRenderer()
    provider = MockVisualEmbeddingProvider()
    vector_store = QdrantVectorStore(collection_name="smoke_pages", client=QdrantClient(":memory:"))
    ingestion = IngestionService(
        repository=repo,
        storage=storage,
        renderer=renderer,
        embedding_provider=provider,
        vector_store=vector_store,
        render_dpi=96,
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
    )

    upload = docs.upload_document(
        filename="smoke.pdf",
        content_type="application/pdf",
        data=_make_pdf(["Chart A", "Table B"]),
    )
    assert upload.document.status == DocumentStatus.READY

    result = search.search(query="Find the chart", limit=2)
    assert len(result.results) == 2
    assert result.is_mock is True
