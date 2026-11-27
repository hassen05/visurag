"""RQ worker task entrypoints for asynchronous ingestion and visual indexing."""

from __future__ import annotations

from uuid import UUID

from visurag.application.documents import IngestionService
from visurag.config import get_settings
from visurag.database.postgres import PostgresMetadataRepository
from visurag.embeddings.factory import create_embedding_provider
from visurag.ingestion.renderer import PyMuPdfRenderer
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.storage.local import LocalFileStorage


def process_ingestion_job(document_id: str, job_id: str) -> str:
    """RQ job entrypoint executed by the worker container."""
    settings = get_settings()
    repository = PostgresMetadataRepository(settings.database_url)
    storage = LocalFileStorage(settings.storage_root)
    renderer = PyMuPdfRenderer()
    embedding_provider = create_embedding_provider(settings)
    qdrant_api_key = (
        settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key is not None else None
    )
    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        qdrant_url=settings.qdrant_url,
        api_key=qdrant_api_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    service = IngestionService(
        repository=repository,
        storage=storage,
        renderer=renderer,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        render_dpi=settings.pdf_render_dpi,
        max_pages_per_document=settings.max_pages_per_document,
        embedding_batch_size=settings.embedding_batch_size,
    )
    job = service.process_job(UUID(document_id), UUID(job_id))
    return job.status.value
