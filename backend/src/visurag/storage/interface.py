"""Object storage interface and internal storage key helpers."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID


def document_prefix(document_id: UUID) -> str:
    """Internal storage key prefix for all assets belonging to a document."""
    return f"documents/{document_id}"


def source_pdf_key(document_id: UUID) -> str:
    """Internal storage key for the original uploaded PDF."""
    return f"documents/{document_id}/source.pdf"


def page_image_key(document_id: UUID, page_id: UUID) -> str:
    """Internal storage key for a rendered page PNG."""
    return f"documents/{document_id}/pages/{page_id}.png"


class ObjectStorage(Protocol):
    """Storage abstraction so local filesystem can later be swapped for S3/MinIO."""

    def put_bytes(self, key: str, data: bytes) -> None:
        """Persist raw bytes under the given internal key."""
        ...

    def get_bytes(self, key: str) -> bytes:
        """Read raw bytes stored under the given internal key."""
        ...

    def exists(self, key: str) -> bool:
        """Return True if an object exists at the given internal key."""
        ...

    def delete(self, key: str) -> None:
        """Delete a single stored object if it exists."""
        ...

    def delete_prefix(self, prefix: str) -> None:
        """Delete all stored objects under the given internal key prefix."""
        ...
