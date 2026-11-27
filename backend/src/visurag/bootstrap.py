"""Shared infrastructure-to-application service wiring for REST API and MCP server."""

from __future__ import annotations

from dataclasses import dataclass

from visurag.answer.factory import create_answer_provider
from visurag.application.answer import AnswerService
from visurag.application.calculation import CalculationService
from visurag.application.documents import DocumentService
from visurag.application.history import HistoryService
from visurag.application.search import SearchService
from visurag.config import Settings
from visurag.database.postgres import PostgresMetadataRepository
from visurag.database.repository import MetadataRepository
from visurag.embeddings.factory import create_embedding_provider
from visurag.ingestion.queue import RqJobQueue
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage.local import LocalFileStorage


@dataclass(frozen=True)
class ServiceContainer:
    """Shared application services used identically by REST and MCP entrypoints."""

    document_service: DocumentService
    search_service: SearchService
    answer_service: AnswerService
    history_service: HistoryService
    calculation_service: CalculationService
    repository: MetadataRepository


def build_default_services(settings: Settings) -> ServiceContainer:
    """Construct default application services from typed environment settings."""
    repository = PostgresMetadataRepository(settings.database_url)
    storage = LocalFileStorage(settings.storage_root)
    renderer = PyMuPdfRenderer()
    job_queue = RqJobQueue(settings.redis_url, queue_name=settings.rq_queue_name)
    qdrant_api_key = (
        settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key is not None else None
    )
    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        qdrant_url=settings.qdrant_url,
        api_key=qdrant_api_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    embedding_provider = create_embedding_provider(settings)
    answer_provider = create_answer_provider(settings)

    document_service = DocumentService(
        repository=repository,
        storage=storage,
        renderer=renderer,
        job_queue=job_queue,
        vector_deleter=vector_store,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        max_pages_per_document=settings.max_pages_per_document,
    )
    search_service = SearchService(
        repository=repository,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        default_limit=settings.default_search_limit,
        max_limit=settings.max_search_limit,
    )
    answer_service = AnswerService(
        search_service=search_service,
        document_service=document_service,
        answer_provider=answer_provider,
        max_evidence_pages=settings.max_answer_evidence_pages,
    )
    history_service = HistoryService(repository=repository)
    calculation_service = CalculationService()
    return ServiceContainer(
        document_service=document_service,
        search_service=search_service,
        answer_service=answer_service,
        history_service=history_service,
        calculation_service=calculation_service,
        repository=repository,
    )
