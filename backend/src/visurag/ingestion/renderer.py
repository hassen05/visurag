"""PDF inspection and page rendering using PyMuPDF."""

from __future__ import annotations

from collections.abc import Iterator

import pymupdf

from visurag.domain.errors import PdfRenderError
from visurag.domain.models import RenderedPage
from visurag.ingestion.interfaces import PdfRenderer


class PyMuPdfRenderer(PdfRenderer):
    """PyMuPDF-backed PDF parser and renderer."""

    def _open_pdf(self, pdf_bytes: bytes) -> pymupdf.Document:
        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            raise PdfRenderError("Malformed or unreadable PDF document.") from exc

        if doc.needs_pass:
            doc.close()
            raise PdfRenderError("Password-protected PDFs are not supported.")

        if doc.page_count < 1:
            doc.close()
            raise PdfRenderError("PDF document contains no pages.")

        return doc

    def inspect_page_count(self, pdf_bytes: bytes) -> int:
        doc = self._open_pdf(pdf_bytes)
        try:
            return int(doc.page_count)
        finally:
            doc.close()

    def render_pages(self, pdf_bytes: bytes, *, dpi: int = 150) -> Iterator[RenderedPage]:
        doc = self._open_pdf(pdf_bytes)
        try:
            for index in range(doc.page_count):
                try:
                    page = doc.load_page(index)
                    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
                    png_bytes = pixmap.tobytes("png")
                    extracted_text = page.get_text("text").strip() or None
                except Exception as exc:
                    raise PdfRenderError(f"Failed to render page {index + 1}.") from exc

                yield RenderedPage(
                    page_number=index + 1,
                    width=int(pixmap.width),
                    height=int(pixmap.height),
                    image_bytes=png_bytes,
                    mime_type="image/png",
                    text_content=extracted_text,
                )
        finally:
            doc.close()
