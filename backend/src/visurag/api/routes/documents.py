"""REST endpoints for PDF document upload, lifecycle, ingestion jobs, and page previews."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Query, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from visurag.application.documents import DocumentService
from visurag.domain.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    JobStatus,
    Page,
    VisualIndexStatus,
)

router = APIRouter(prefix="/api/v1", tags=["documents"])


class DocumentResponse(BaseModel):
    id: UUID
    filename: str
    content_sha256: str
    mime_type: str
    file_size_bytes: int
    page_count: int
    status: DocumentStatus
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_domain(cls, doc: Document) -> DocumentResponse:
        return cls(
            id=doc.id,
            filename=doc.filename,
            content_sha256=doc.content_sha256,
            mime_type=doc.mime_type,
            file_size_bytes=doc.file_size_bytes,
            page_count=doc.page_count,
            status=doc.status,
            error_message=doc.error_message,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )


class IngestionJobResponse(BaseModel):
    id: UUID
    document_id: UUID
    status: JobStatus
    progress_current: int
    progress_total: int
    error_message: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_domain(cls, job: IngestionJob) -> IngestionJobResponse:
        return cls(
            id=job.id,
            document_id=job.document_id,
            status=job.status,
            progress_current=job.progress_current,
            progress_total=job.progress_total,
            error_message=job.error_message,
            started_at=job.started_at,
            finished_at=job.finished_at,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )


class PageResponse(BaseModel):
    id: UUID
    document_id: UUID
    page_number: int
    width: int
    height: int
    visual_index_status: VisualIndexStatus
    image_url: str
    created_at: datetime

    @classmethod
    def from_domain(cls, page: Page) -> PageResponse:
        return cls(
            id=page.id,
            document_id=page.document_id,
            page_number=page.page_number,
            width=page.width,
            height=page.height,
            visual_index_status=page.visual_index_status,
            image_url=f"/api/v1/pages/{page.id}/image",
            created_at=page.created_at,
        )


class DocumentUploadResponse(BaseModel):
    document: DocumentResponse
    job: IngestionJobResponse
    deduplicated: bool


class DocumentRetryResponse(BaseModel):
    document: DocumentResponse
    job: IngestionJobResponse


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    count: int


class DocumentDetailResponse(BaseModel):
    document: DocumentResponse
    latest_job: IngestionJobResponse | None = None
    pages: list[PageResponse]


def _get_document_service(request: Request) -> DocumentService:
    return request.app.state.document_service


@router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
) -> JSONResponse:
    """Upload a PDF document and enqueue asynchronous page rendering."""
    service = _get_document_service(request)
    max_bytes: int = request.app.state.settings.max_upload_size_bytes

    # Bound in-memory read to max_bytes + 1 so oversize uploads are rejected cleanly
    data = await file.read(max_bytes + 1)
    await file.close()

    result = service.upload_document(
        filename=file.filename,
        content_type=file.content_type,
        data=data,
    )
    payload = DocumentUploadResponse(
        document=DocumentResponse.from_domain(result.document),
        job=IngestionJobResponse.from_domain(result.job),
        deduplicated=result.deduplicated,
    )
    status_code = (
        status.HTTP_200_OK
        if result.deduplicated and result.document.status == DocumentStatus.READY
        else status.HTTP_202_ACCEPTED
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(
    request: Request,
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """List uploaded documents with optional status filter and pagination."""
    service = _get_document_service(request)
    docs = service.list_documents(status=status_filter, limit=limit, offset=offset)
    return DocumentListResponse(
        documents=[DocumentResponse.from_domain(doc) for doc in docs],
        count=len(docs),
    )


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
def get_document(request: Request, document_id: UUID) -> DocumentDetailResponse:
    """Retrieve document metadata, latest ingestion job, and rendered page references."""
    service = _get_document_service(request)
    detail = service.get_document_detail(document_id)
    return DocumentDetailResponse(
        document=DocumentResponse.from_domain(detail.document),
        latest_job=(
            IngestionJobResponse.from_domain(detail.latest_job)
            if detail.latest_job is not None
            else None
        ),
        pages=[PageResponse.from_domain(page) for page in detail.pages],
    )


@router.post(
    "/documents/{document_id}/retry",
    response_model=DocumentRetryResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_document(request: Request, document_id: UUID) -> DocumentRetryResponse:
    """Retry ingestion for a failed document."""
    service = _get_document_service(request)
    document, job = service.retry_document(document_id)
    return DocumentRetryResponse(
        document=DocumentResponse.from_domain(document),
        job=IngestionJobResponse.from_domain(job),
    )


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(request: Request, document_id: UUID) -> Response:
    """Delete a document along with its pages, jobs, vectors, and stored files."""
    service = _get_document_service(request)
    service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/jobs/{job_id}", response_model=IngestionJobResponse)
def get_job(request: Request, job_id: UUID) -> IngestionJobResponse:
    """Retrieve ingestion job status and page rendering progress."""
    service = _get_document_service(request)
    job = service.get_job(job_id)
    return IngestionJobResponse.from_domain(job)


@router.get("/pages/{page_id}", response_model=PageResponse)
def get_page(request: Request, page_id: UUID) -> PageResponse:
    """Retrieve page metadata and image route (never internal filesystem paths)."""
    service = _get_document_service(request)
    page = service.get_page(page_id)
    return PageResponse.from_domain(page)


@router.get("/pages/{page_id}/image")
def get_page_image(request: Request, page_id: UUID) -> Response:
    """Serve the rendered PNG image for a page."""
    service = _get_document_service(request)
    image_bytes, media_type = service.get_page_image(page_id)
    return Response(
        content=image_bytes,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=3600"},
    )
