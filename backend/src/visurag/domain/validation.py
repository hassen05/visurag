"""Pure validation rules for PDF uploads."""

from __future__ import annotations

import hashlib
import re

from visurag.domain.errors import ValidationError

ALLOWED_PDF_MIME_TYPES = frozenset({"application/pdf", "application/x-pdf"})
PDF_MAGIC_PREFIX = b"%PDF-"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def sanitize_display_filename(raw_filename: str | None) -> str:
    """Sanitize a user-supplied filename for display metadata only.

    The returned string must never be used as a filesystem path.
    """
    if not raw_filename:
        return "document.pdf"
    # Strip both POSIX and Windows directory components
    base = raw_filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    cleaned = _CONTROL_CHARS_RE.sub("", base).strip()
    if not cleaned or cleaned in {".", ".."}:
        return "document.pdf"
    if len(cleaned) > 255:
        cleaned = cleaned[:255]
    return cleaned


def normalize_mime_type(content_type: str | None) -> str:
    """Strip MIME parameters and lowercase the media type."""
    if not content_type:
        return ""
    return content_type.split(";", maxsplit=1)[0].strip().lower()


def validate_pdf_upload(
    *,
    filename: str | None,
    content_type: str | None,
    data: bytes,
    max_size_bytes: int,
) -> tuple[str, str, str]:
    """Validate uploaded PDF bytes, MIME type, signature, and size.

    Returns (sanitized_filename, normalized_mime_type, content_sha256).
    """
    mime = normalize_mime_type(content_type)
    if mime not in ALLOWED_PDF_MIME_TYPES:
        raise ValidationError(
            "Only PDF files are supported (expected Content-Type 'application/pdf')."
        )

    if not data:
        raise ValidationError("Uploaded PDF file is empty.")

    if len(data) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise ValidationError(f"Uploaded file exceeds the maximum allowed size of {max_mb} MB.")

    # Allow leading whitespace/BOM before %PDF-? Strict check on first 1024 bytes per PDF spec
    header_window = data[:1024]
    if PDF_MAGIC_PREFIX not in header_window or not data.lstrip().startswith(PDF_MAGIC_PREFIX):
        raise ValidationError("Invalid file signature: uploaded file is not a valid PDF.")

    safe_name = sanitize_display_filename(filename)
    sha256 = hashlib.sha256(data).hexdigest()
    return safe_name, "application/pdf", sha256
