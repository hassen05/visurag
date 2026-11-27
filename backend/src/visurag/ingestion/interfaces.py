"""Pure interfaces for PDF rendering and async ingestion queues (no vendor imports)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol
from uuid import UUID

from visurag.domain.models import RenderedPage


class PdfRenderer(Protocol):
    """Interface for inspecting and rendering PDF pages to PNG images."""

    def inspect_page_count(self, pdf_bytes: bytes) -> int:
        """Validate PDF structure and return its page count."""
        ...

    def render_pages(self, pdf_bytes: bytes, *, dpi: int = 150) -> Iterator[RenderedPage]:
        """Yield 1-based rendered pages as PNG images."""
        ...


class JobQueue(Protocol):
    """Queue interface for scheduling asynchronous document ingestion."""

    def enqueue_ingestion(self, document_id: UUID, job_id: UUID) -> str:
        """Enqueue an ingestion job and return a queue tracking identifier."""
        ...
