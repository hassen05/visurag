"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from visurag import __version__
from visurag.answer.factory import create_answer_provider
from visurag.api.routes.answer import router as answer_router
from visurag.api.routes.calculate import router as calculate_router
from visurag.api.routes.documents import router as documents_router
from visurag.api.routes.health import router as health_router
from visurag.api.routes.history import router as history_router
from visurag.api.routes.search import router as search_router
from visurag.api.routes.settings import router as settings_router
from visurag.application.answer import AnswerService
from visurag.application.calculation import CalculationService
from visurag.application.documents import DocumentService
from visurag.application.health import HealthService
from visurag.application.history import HistoryService
from visurag.application.search import SearchService
from visurag.bootstrap import build_default_services
from visurag.config import Settings, get_settings
from visurag.database.health import PostgresHealthProbe
from visurag.database.memory import InMemoryMetadataRepository
from visurag.database.repository import MetadataRepository
from visurag.domain.errors import (
    AnswerProviderError,
    ConflictError,
    EmbeddingProviderError,
    NotFoundError,
    PdfRenderError,
    StorageError,
    ValidationError,
    VectorStoreError,
    VisuRAGError,
)
from visurag.ingestion.health import RedisHealthProbe
from visurag.logging_config import configure_logging
from visurag.retrieval.health import QdrantHealthProbe

logger = logging.getLogger(__name__)


def build_default_health_service(settings: Settings) -> HealthService:
    """Construct the default readiness service for PostgreSQL, Redis, and Qdrant."""
    timeout = settings.dependency_check_timeout_seconds
    qdrant_api_key = (
        settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key is not None else None
    )
    return HealthService(
        probes=[
            PostgresHealthProbe(settings.database_url, timeout_seconds=timeout),
            RedisHealthProbe(settings.redis_url, timeout_seconds=timeout),
            QdrantHealthProbe(
                settings.qdrant_url,
                api_key=qdrant_api_key,
                timeout_seconds=timeout,
            ),
        ]
    )


def create_app(
    settings: Settings | None = None,
    health_service: HealthService | None = None,
    document_service: DocumentService | None = None,
    search_service: SearchService | None = None,
    answer_service: AnswerService | None = None,
    history_service: HistoryService | None = None,
) -> FastAPI:
    """Create and configure the VisuRAG FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    repository_to_bootstrap: MetadataRepository | None = None
    if document_service is None or search_service is None:
        container = build_default_services(resolved_settings)
        repository_to_bootstrap = container.repository
        resolved_doc_service = document_service or container.document_service
        resolved_search_service = search_service or container.search_service
        resolved_answer_service = answer_service or (
            container.answer_service
            if document_service is None and search_service is None
            else AnswerService(
                search_service=resolved_search_service,
                document_service=resolved_doc_service,
                answer_provider=create_answer_provider(resolved_settings),
                max_evidence_pages=resolved_settings.max_answer_evidence_pages,
            )
        )
        resolved_history_service = history_service or (
            container.history_service
            if document_service is None and search_service is None
            else HistoryService(InMemoryMetadataRepository())
        )
    else:
        resolved_doc_service = document_service
        resolved_search_service = search_service
        resolved_answer_service = answer_service or AnswerService(
            search_service=resolved_search_service,
            document_service=resolved_doc_service,
            answer_provider=create_answer_provider(resolved_settings),
            max_evidence_pages=resolved_settings.max_answer_evidence_pages,
        )
        resolved_history_service = history_service or HistoryService(InMemoryMetadataRepository())

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if repository_to_bootstrap is not None and resolved_settings.env != "test":
            try:
                repository_to_bootstrap.ensure_schema()
            except Exception as exc:
                logger.warning(
                    "Database schema bootstrap deferred: %s",
                    type(exc).__name__,
                )
        yield

    application = FastAPI(
        title="VisuRAG API",
        version=__version__,
        description="MCP-native visual document retrieval and intelligence server",
        lifespan=lifespan,
    )

    application.state.settings = resolved_settings
    application.state.health_service = health_service or build_default_health_service(
        resolved_settings
    )
    application.state.document_service = resolved_doc_service
    application.state.search_service = resolved_search_service
    application.state.answer_service = resolved_answer_service
    application.state.history_service = resolved_history_service
    application.state.calculation_service = CalculationService()

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "Request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @application.exception_handler(ValidationError)
    async def validation_error_handler(_request: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(NotFoundError)
    async def not_found_error_handler(_request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(ConflictError)
    async def conflict_error_handler(_request: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.exception_handler(StorageError)
    async def storage_error_handler(request: Request, _exc: StorageError) -> JSONResponse:
        logger.error("StorageError on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "File storage operation failed."})

    @application.exception_handler(PdfRenderError)
    async def pdf_render_error_handler(_request: Request, exc: PdfRenderError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @application.exception_handler(EmbeddingProviderError)
    async def embedding_error_handler(
        request: Request, exc: EmbeddingProviderError
    ) -> JSONResponse:
        logger.error("EmbeddingProviderError on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @application.exception_handler(VectorStoreError)
    async def vector_store_error_handler(request: Request, exc: VectorStoreError) -> JSONResponse:
        logger.error("VectorStoreError on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @application.exception_handler(AnswerProviderError)
    async def answer_provider_error_handler(
        request: Request, exc: AnswerProviderError
    ) -> JSONResponse:
        logger.error("AnswerProviderError on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @application.exception_handler(VisuRAGError)
    async def visurag_error_handler(request: Request, exc: VisuRAGError) -> JSONResponse:
        logger.error(
            "Application error %s on %s %s",
            type(exc).__name__,
            request.method,
            request.url.path,
        )
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled %s on %s %s",
            type(exc).__name__,
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(search_router)
    application.include_router(answer_router)
    application.include_router(history_router)
    application.include_router(calculate_router)
    application.include_router(settings_router)
    return application


app = create_app()
