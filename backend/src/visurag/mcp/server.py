"""FastMCP server exposing VisuRAG retrieval, metadata, page access, and calculation tools.

Shares the exact same application service layer as the REST API (never duplicates business logic).
"""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import UUID

from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image
from mcp.types import TextContent

from visurag.application.calculation import CalculationService
from visurag.application.documents import DocumentService
from visurag.application.search import SearchService
from visurag.bootstrap import build_default_services
from visurag.config import Settings, get_settings
from visurag.domain.calculation import StructuredOperation
from visurag.domain.errors import VisuRAGError
from visurag.domain.models import DocumentStatus

SCORE_NOTE = "Ranking scores are model- and index-specific, not calibrated probabilities."


def _parse_uuid(raw: str, label: str) -> UUID:
    try:
        return UUID(raw.strip())
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid {label}: expected a valid UUID string.") from exc


def _page_resource_uri(page_id: UUID) -> str:
    return f"visurag://pages/{page_id}/image"


def _rest_image_url(page_id: UUID) -> str:
    return f"/api/v1/pages/{page_id}/image"


def create_mcp_server(
    *,
    settings: Settings | None = None,
    document_service: DocumentService | None = None,
    search_service: SearchService | None = None,
    calculation_service: CalculationService | None = None,
) -> FastMCP:
    """Create and configure the VisuRAG FastMCP server."""
    resolved_settings = settings or get_settings()

    if document_service is None or search_service is None or calculation_service is None:
        container = build_default_services(resolved_settings)
        doc_svc = document_service or container.document_service
        search_svc = search_service or container.search_service
        calc_svc = calculation_service or container.calculation_service
    else:
        doc_svc = document_service
        search_svc = search_service
        calc_svc = calculation_service

    mcp = FastMCP(
        name="VisuRAG",
        instructions=(
            "VisuRAG provides visual PDF page retrieval, document/page metadata, "
            "rendered page images, and deterministic arithmetic verification. "
            "Retrieval scores are ranking scores, not calibrated probabilities. "
            "Never invent document names, page numbers, or chart values."
        ),
    )

    @mcp.tool()
    def list_documents(
        status: Literal["queued", "processing", "ready", "failed"] | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List ingested PDF documents with optional status filter and bounded pagination."""
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")
        if offset < 0:
            raise ValueError("offset must be >= 0.")

        status_enum = DocumentStatus(status) if status is not None else None
        try:
            docs = doc_svc.list_documents(status=status_enum, limit=limit, offset=offset)
        except VisuRAGError as exc:
            raise ValueError(str(exc)) from exc

        return {
            "documents": [
                {
                    "document_id": str(doc.id),
                    "filename": doc.filename,
                    "page_count": doc.page_count,
                    "file_size_bytes": doc.file_size_bytes,
                    "status": doc.status.value,
                    "error_message": doc.error_message,
                    "created_at": doc.created_at.isoformat(),
                    "updated_at": doc.updated_at.isoformat(),
                }
                for doc in docs
            ],
            "count": len(docs),
            "limit": limit,
            "offset": offset,
        }

    @mcp.tool()
    def search_documents(
        query: str,
        limit: int = 5,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Visually search indexed PDF pages and return ranked page references."""
        parsed_doc_ids: list[UUID] | None = None
        if document_ids:
            parsed_doc_ids = [_parse_uuid(item, "document_id") for item in document_ids]

        try:
            output = search_svc.search(
                query=query,
                limit=limit,
                document_ids=parsed_doc_ids,
            )
        except VisuRAGError as exc:
            raise ValueError(str(exc)) from exc

        return {
            "query": output.query,
            "results": [
                {
                    "document_id": str(item.document_id),
                    "filename": item.filename,
                    "page_id": str(item.page_id),
                    "page_number": item.page_number,
                    "score": item.score,
                    "retrieval_method": item.retrieval_method.value,
                    "image_resource_uri": _page_resource_uri(item.page_id),
                    "rest_image_url": _rest_image_url(item.page_id),
                }
                for item in output.results
            ],
            "retrieval_method": output.retrieval_method.value,
            "is_mock": output.is_mock,
            "embedding_provider": output.provider_name,
            "embedding_model": output.model_name,
            "score_note": SCORE_NOTE,
        }

    @mcp.tool()
    def get_page(
        page_id: str,
        include_image: bool = False,
    ) -> ToolResult:
        """Retrieve metadata for a rendered PDF page and optionally inline the PNG image."""
        parsed_page_id = _parse_uuid(page_id, "page_id")
        try:
            page = doc_svc.get_page(parsed_page_id)
            doc = doc_svc.get_document(page.document_id)
        except VisuRAGError as exc:
            raise ValueError(str(exc)) from exc

        metadata: dict[str, Any] = {
            "page_id": str(page.id),
            "document_id": str(page.document_id),
            "filename": doc.filename,
            "page_number": page.page_number,
            "width": page.width,
            "height": page.height,
            "visual_index_status": page.visual_index_status.value,
            "image_resource_uri": _page_resource_uri(page.id),
            "rest_image_url": _rest_image_url(page.id),
            "created_at": page.created_at.isoformat(),
        }

        text_block = TextContent(type="text", text=json.dumps(metadata))
        if not include_image:
            return ToolResult(content=[text_block], structured_content=metadata)

        try:
            image_bytes, _media_type = doc_svc.get_page_image(parsed_page_id)
        except VisuRAGError as exc:
            raise ValueError(str(exc)) from exc

        return ToolResult(
            content=[text_block, Image(data=image_bytes, format="png").to_image_content()],
            structured_content=metadata,
        )

    @mcp.tool()
    def get_document_metadata(document_id: str) -> dict[str, Any]:
        """Retrieve document metadata, ingestion status, latest job, and page references."""
        parsed_doc_id = _parse_uuid(document_id, "document_id")
        try:
            detail = doc_svc.get_document_detail(parsed_doc_id)
        except VisuRAGError as exc:
            raise ValueError(str(exc)) from exc

        doc = detail.document
        latest_job = detail.latest_job
        return {
            "document_id": str(doc.id),
            "filename": doc.filename,
            "content_sha256": doc.content_sha256,
            "mime_type": doc.mime_type,
            "file_size_bytes": doc.file_size_bytes,
            "page_count": doc.page_count,
            "status": doc.status.value,
            "error_message": doc.error_message,
            "created_at": doc.created_at.isoformat(),
            "updated_at": doc.updated_at.isoformat(),
            "latest_job": (
                {
                    "job_id": str(latest_job.id),
                    "status": latest_job.status.value,
                    "progress_current": latest_job.progress_current,
                    "progress_total": latest_job.progress_total,
                    "error_message": latest_job.error_message,
                }
                if latest_job is not None
                else None
            ),
            "pages": [
                {
                    "page_id": str(page.id),
                    "page_number": page.page_number,
                    "width": page.width,
                    "height": page.height,
                    "visual_index_status": page.visual_index_status.value,
                    "image_resource_uri": _page_resource_uri(page.id),
                    "rest_image_url": _rest_image_url(page.id),
                }
                for page in detail.pages
            ],
        }

    @mcp.tool()
    def verify_calculation(
        expression: str | None = None,
        variables: dict[str, float] | None = None,
        operation: StructuredOperation | None = None,
        values: list[float] | None = None,
        precision: int | None = None,
    ) -> dict[str, Any]:
        """Verify arithmetic using a safe constrained expression or structured operation.

        Validates calculations on the supplied numeric values only; does not verify
        that values were read accurately from a chart or document.
        """
        try:
            calc = calc_svc.verify(
                expression=expression,
                variables=variables,
                operation=operation,
                values=values,
                precision=precision,
            )
        except VisuRAGError as exc:
            raise ValueError(str(exc)) from exc

        return {
            "result": calc.result,
            "formula": calc.formula,
            "inputs": calc.inputs,
            "trace": calc.trace,
            "disclaimer": calc.disclaimer,
        }

    @mcp.resource("visurag://pages/{page_id}/image", mime_type="image/png")
    def read_page_image_resource(page_id: str) -> bytes:
        """Read the original rendered PNG bytes for a VisuRAG page."""
        parsed_page_id = _parse_uuid(page_id, "page_id")
        try:
            image_bytes, _media_type = doc_svc.get_page_image(parsed_page_id)
        except VisuRAGError as exc:
            raise ValueError(str(exc)) from exc
        return image_bytes

    return mcp
