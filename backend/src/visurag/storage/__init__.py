"""File/object storage abstractions and local filesystem adapter."""

from visurag.storage.interface import (
    ObjectStorage,
    document_prefix,
    page_image_key,
    source_pdf_key,
)
from visurag.storage.local import LocalFileStorage

__all__ = [
    "LocalFileStorage",
    "ObjectStorage",
    "document_prefix",
    "page_image_key",
    "source_pdf_key",
]
