"""Tests for LocalFileStorage and path-traversal protection."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from visurag.domain.errors import NotFoundError, StorageError
from visurag.storage import LocalFileStorage, document_prefix, page_image_key, source_pdf_key


def test_local_storage_put_get_exists_delete_and_prefix(tmp_path: Path) -> None:
    storage = LocalFileStorage(tmp_path / "storage")
    doc_id = uuid4()
    page_id = uuid4()

    pdf_key = source_pdf_key(doc_id)
    img_key = page_image_key(doc_id, page_id)

    storage.put_bytes(pdf_key, b"%PDF-1.4 sample")
    storage.put_bytes(img_key, b"\x89PNG\r\n\x1a\npng-data")

    assert storage.exists(pdf_key)
    assert storage.get_bytes(pdf_key) == b"%PDF-1.4 sample"
    assert storage.get_bytes(img_key) == b"\x89PNG\r\n\x1a\npng-data"

    storage.delete(img_key)
    assert not storage.exists(img_key)

    storage.delete_prefix(document_prefix(doc_id))
    assert not storage.exists(pdf_key)


def test_local_storage_missing_object_raises_not_found(tmp_path: Path) -> None:
    storage = LocalFileStorage(tmp_path / "storage")
    with pytest.raises(NotFoundError):
        storage.get_bytes("documents/missing/source.pdf")


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "/",
        "/etc/passwd",
        "../outside.txt",
        "documents/../../etc/passwd",
        "documents/./file.pdf",
        r"documents\evil.pdf",
        "documents/null\x00byte.pdf",
        "documents//double-slash.pdf",
    ],
)
def test_local_storage_rejects_path_traversal_keys(tmp_path: Path, bad_key: str) -> None:
    storage = LocalFileStorage(tmp_path / "storage")
    with pytest.raises(StorageError):
        storage.put_bytes(bad_key, b"payload")
    with pytest.raises(StorageError):
        storage.get_bytes(bad_key)
    with pytest.raises(StorageError):
        storage.delete_prefix(bad_key)
