"""Domain entities for documents, pages, and ingestion jobs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import UUID


class DocumentStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class VisualIndexStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class RetrievalMethod(StrEnum):
    VISUAL = "visual"
    VISUAL_MOCK = "visual_mock"
    TEXT = "text"
    HYBRID = "hybrid"
    HYBRID_MOCK = "hybrid_mock"


class SearchMode(StrEnum):
    VISUAL = "visual"
    TEXT = "text"
    HYBRID = "hybrid"


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    PROVIDER_NOT_CONFIGURED = "provider_not_configured"


class HistoryKind(StrEnum):
    SEARCH = "search"
    ANSWER = "answer"


MultiVector = list[list[float]]


@dataclass(frozen=True)
class Document:
    """Stored PDF document metadata."""

    id: UUID
    filename: str
    content_sha256: str
    mime_type: str
    file_size_bytes: int
    page_count: int
    status: DocumentStatus
    error_message: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class Page:
    """Rendered page belonging to a document.

    `image_path` is an internal storage key and must never be exposed to clients.
    `page_number` is 1-based.
    """

    id: UUID
    document_id: UUID
    page_number: int
    image_path: str
    width: int
    height: int
    visual_index_status: VisualIndexStatus
    text_content: str | None
    created_at: datetime


@dataclass(frozen=True)
class IngestionJob:
    """Asynchronous document ingestion job record."""

    id: UUID
    document_id: UUID
    status: JobStatus
    progress_current: int
    progress_total: int
    error_message: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class RenderedPage:
    """In-memory output of rendering a single PDF page to an image."""

    page_number: int
    width: int
    height: int
    image_bytes: bytes
    mime_type: str = "image/png"
    text_content: str | None = None


@dataclass(frozen=True)
class PageVectorRecord:
    """Multivector representation and minimal ID payload for a single PDF page.

    Never includes image bytes or internal filesystem paths.
    """

    page_id: UUID
    document_id: UUID
    page_number: int
    vectors: MultiVector


@dataclass(frozen=True)
class VectorMatch:
    """Raw ranked match returned from the vector index."""

    page_id: UUID
    document_id: UUID
    page_number: int
    score: float


@dataclass(frozen=True)
class SearchResult:
    """Enriched visual page retrieval result."""

    document_id: UUID
    filename: str
    page_id: UUID
    page_number: int
    score: float
    retrieval_method: RetrievalMethod
    matched_text: str | None = None


@dataclass(frozen=True)
class SearchOutput:
    """Complete search response returned by SearchService."""

    query: str
    results: list[SearchResult]
    retrieval_method: RetrievalMethod
    is_mock: bool
    provider_name: str
    model_name: str


@dataclass(frozen=True)
class AnswerEvidencePage:
    """Single retrieved page image passed to a VisionAnswerProvider."""

    document_id: UUID
    filename: str
    page_id: UUID
    page_number: int
    image_bytes: bytes
    mime_type: str = "image/png"


@dataclass(frozen=True)
class RawCitation:
    """Unvalidated citation returned by a vision answer provider."""

    page_id: str
    document_id: str | None = None
    filename: str | None = None
    page_number: int | None = None


@dataclass(frozen=True)
class ProviderAnswerOutput:
    """Raw structured response returned by a VisionAnswerProvider before citation validation."""

    sufficient_evidence: bool
    answer: str | None
    citations: list[RawCitation]
    reason: str | None = None


@dataclass(frozen=True)
class Citation:
    """Verified citation guaranteed to reference a retrieved page."""

    document_id: UUID
    filename: str
    page_id: UUID
    page_number: int


@dataclass(frozen=True)
class GroundedAnswerOutput:
    """Validated grounded answer response returned by AnswerService."""

    query: str
    status: AnswerStatus
    answer: str | None
    message: str | None
    citations: list[Citation]
    evidence: list[SearchResult]
    is_mock_retrieval: bool
    answer_provider: str
    answer_model: str | None


@dataclass(frozen=True)
class QueryHistoryEntry:
    """Persisted record of a user search or grounded answer invocation."""

    id: UUID
    query: str
    kind: HistoryKind
    mode: SearchMode
    result_limit: int
    document_ids: tuple[UUID, ...]
    status: str
    answer: str | None
    message: str | None
    citations: tuple[Citation, ...]
    evidence: tuple[SearchResult, ...]
    is_mock_retrieval: bool
    retrieval_method: RetrievalMethod
    provider_name: str | None
    model_name: str | None
    created_at: datetime
