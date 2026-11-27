"""Local filesystem implementation of ObjectStorage with path-traversal guards."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from visurag.domain.errors import NotFoundError, StorageError


class LocalFileStorage:
    """Stores PDFs and rendered page images inside a bounded local root directory."""

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir).resolve()

    def _resolve_key(self, key: str) -> Path:
        if not key or "\x00" in key or "\\" in key or key.startswith("/"):
            raise StorageError("Invalid storage key.")

        parts = key.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise StorageError("Invalid storage key segment.")

        candidate = (self._root.joinpath(*parts)).resolve()
        if candidate == self._root or not candidate.is_relative_to(self._root):
            raise StorageError("Storage key escapes root directory.")
        return candidate

    def put_bytes(self, key: str, data: bytes) -> None:
        target = self._resolve_key(key)
        target.parent.mkdir(parents=True, exist_ok=True)

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=".tmp-",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(data)
                tmp_file.flush()
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            raise StorageError("Failed to write object to local storage.") from exc
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def get_bytes(self, key: str) -> bytes:
        target = self._resolve_key(key)
        if not target.is_file():
            raise NotFoundError("Stored file was not found.")
        try:
            return target.read_bytes()
        except OSError as exc:
            raise StorageError("Failed to read object from local storage.") from exc

    def exists(self, key: str) -> bool:
        target = self._resolve_key(key)
        return target.is_file()

    def delete(self, key: str) -> None:
        target = self._resolve_key(key)
        try:
            if target.is_file():
                target.unlink()
        except OSError as exc:
            raise StorageError("Failed to delete object from local storage.") from exc

    def delete_prefix(self, prefix: str) -> None:
        target = self._resolve_key(prefix)
        try:
            if target.is_dir():
                shutil.rmtree(target)
            elif target.is_file():
                target.unlink()
        except OSError as exc:
            raise StorageError("Failed to delete prefix from local storage.") from exc
