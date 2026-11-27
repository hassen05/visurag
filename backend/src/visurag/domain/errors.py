"""Domain-level error hierarchy."""

from __future__ import annotations


class VisuRAGError(Exception):
    """Base error for VisuRAG domain and application errors."""


class ValidationError(VisuRAGError):
    """Client input failed validation (safe message for HTTP 400)."""


class NotFoundError(VisuRAGError):
    """Requested resource does not exist (safe message for HTTP 404)."""


class ConflictError(VisuRAGError):
    """Requested state transition is invalid (safe message for HTTP 409)."""


class StorageError(VisuRAGError):
    """Object storage operation failed or violated safety boundaries."""


class PdfRenderError(VisuRAGError):
    """PDF could not be parsed or rendered cleanly."""


class EmbeddingProviderError(VisuRAGError):
    """Visual embedding provider failed or is misconfigured."""


class VectorStoreError(VisuRAGError):
    """Vector index storage or search operation failed."""


class AnswerProviderError(VisuRAGError):
    """Vision answer model provider failed or returned an unusable response."""
