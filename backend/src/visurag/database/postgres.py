"""PostgreSQL metadata repository using psycopg v3."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from visurag.database.schema import SCHEMA_SQL
from visurag.domain.errors import NotFoundError
from visurag.domain.models import (
    Citation,
    Document,
    DocumentStatus,
    HistoryKind,
    IngestionJob,
    JobStatus,
    Page,
    QueryHistoryEntry,
    RetrievalMethod,
    SearchMode,
    SearchResult,
    VisualIndexStatus,
)


def _row_to_document(row: tuple[Any, ...]) -> Document:
    return Document(
        id=row[0],
        filename=row[1],
        content_sha256=row[2],
        mime_type=row[3],
        file_size_bytes=row[4],
        page_count=row[5],
        status=DocumentStatus(row[6]),
        error_message=row[7],
        created_at=row[8],
        updated_at=row[9],
    )


def _row_to_page(row: tuple[Any, ...]) -> Page:
    return Page(
        id=row[0],
        document_id=row[1],
        page_number=row[2],
        image_path=row[3],
        width=row[4],
        height=row[5],
        visual_index_status=VisualIndexStatus(row[6]),
        text_content=row[7],
        created_at=row[8],
    )


def _row_to_job(row: tuple[Any, ...]) -> IngestionJob:
    return IngestionJob(
        id=row[0],
        document_id=row[1],
        status=JobStatus(row[2]),
        progress_current=row[3],
        progress_total=row[4],
        error_message=row[5],
        started_at=row[6],
        finished_at=row[7],
        created_at=row[8],
        updated_at=row[9],
    )


def _row_to_history(row: tuple[Any, ...]) -> QueryHistoryEntry:
    raw_doc_ids = row[5] if isinstance(row[5], list) else json.loads(row[5])
    raw_citations = row[9] if isinstance(row[9], list) else json.loads(row[9])
    raw_evidence = row[10] if isinstance(row[10], list) else json.loads(row[10])

    return QueryHistoryEntry(
        id=row[0],
        query=row[1],
        kind=HistoryKind(row[2]),
        mode=SearchMode(row[3]),
        result_limit=row[4],
        document_ids=tuple(UUID(str(d)) for d in raw_doc_ids),
        status=row[6],
        answer=row[7],
        message=row[8],
        citations=tuple(
            Citation(
                document_id=UUID(str(c["document_id"])),
                filename=str(c["filename"]),
                page_id=UUID(str(c["page_id"])),
                page_number=int(c["page_number"]),
            )
            for c in raw_citations
        ),
        evidence=tuple(
            SearchResult(
                document_id=UUID(str(e["document_id"])),
                filename=str(e["filename"]),
                page_id=UUID(str(e["page_id"])),
                page_number=int(e["page_number"]),
                score=float(e["score"]),
                retrieval_method=RetrievalMethod(str(e["retrieval_method"])),
                matched_text=e.get("matched_text"),
            )
            for e in raw_evidence
        ),
        is_mock_retrieval=bool(row[11]),
        retrieval_method=RetrievalMethod(row[12]),
        provider_name=row[13],
        model_name=row[14],
        created_at=row[15],
    )


class PostgresMetadataRepository:
    """PostgreSQL implementation of MetadataRepository."""

    def __init__(self, database_url: str, connect_timeout: int = 5) -> None:
        self._database_url = database_url
        self._connect_timeout = connect_timeout

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self._database_url, connect_timeout=self._connect_timeout)

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(SCHEMA_SQL)
            conn.commit()

    def create_document(self, document: Document) -> Document:
        query = """
            INSERT INTO documents (
                id, filename, content_sha256, mime_type, file_size_bytes,
                page_count, status, error_message, created_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, filename, content_sha256, mime_type, file_size_bytes,
                      page_count, status, error_message, created_at, updated_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                query,
                (
                    document.id,
                    document.filename,
                    document.content_sha256,
                    document.mime_type,
                    document.file_size_bytes,
                    document.page_count,
                    document.status.value,
                    document.error_message,
                    document.created_at,
                    document.updated_at,
                ),
            )
            row = cur.fetchone()
            conn.commit()
        assert row is not None
        return _row_to_document(row)

    def get_document(self, document_id: UUID) -> Document | None:
        query = """
            SELECT id, filename, content_sha256, mime_type, file_size_bytes,
                   page_count, status, error_message, created_at, updated_at
            FROM documents
            WHERE id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (document_id,))
            row = cur.fetchone()
        return _row_to_document(row) if row is not None else None

    def get_document_by_sha256(self, content_sha256: str) -> Document | None:
        query = """
            SELECT id, filename, content_sha256, mime_type, file_size_bytes,
                   page_count, status, error_message, created_at, updated_at
            FROM documents
            WHERE content_sha256 = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (content_sha256,))
            row = cur.fetchone()
        return _row_to_document(row) if row is not None else None

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Document]:
        if status is not None:
            query = """
                SELECT id, filename, content_sha256, mime_type, file_size_bytes,
                       page_count, status, error_message, created_at, updated_at
                FROM documents
                WHERE status = %s
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
            """
            params: tuple[Any, ...] = (status.value, limit, offset)
        else:
            query = """
                SELECT id, filename, content_sha256, mime_type, file_size_bytes,
                       page_count, status, error_message, created_at, updated_at
                FROM documents
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
            """
            params = (limit, offset)

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
        return [_row_to_document(row) for row in rows]

    def update_document_status(
        self,
        document_id: UUID,
        status: DocumentStatus,
        *,
        page_count: int | None = None,
        error_message: str | None = None,
        updated_at: datetime | None = None,
    ) -> Document:
        now = updated_at or datetime.now(UTC)
        query = """
            UPDATE documents
            SET status = %s,
                page_count = COALESCE(%s, page_count),
                error_message = %s,
                updated_at = %s
            WHERE id = %s
            RETURNING id, filename, content_sha256, mime_type, file_size_bytes,
                      page_count, status, error_message, created_at, updated_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (status.value, page_count, error_message, now, document_id))
            row = cur.fetchone()
            conn.commit()
        if row is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")
        return _row_to_document(row)

    def delete_document(self, document_id: UUID) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    def upsert_page(self, page: Page) -> Page:
        query = """
            INSERT INTO pages (
                id, document_id, page_number, image_path, width, height,
                visual_index_status, text_content, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id, page_number) DO UPDATE SET
                image_path = EXCLUDED.image_path,
                width = EXCLUDED.width,
                height = EXCLUDED.height,
                visual_index_status = EXCLUDED.visual_index_status,
                text_content = EXCLUDED.text_content
            RETURNING id, document_id, page_number, image_path, width, height,
                      visual_index_status, text_content, created_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                query,
                (
                    page.id,
                    page.document_id,
                    page.page_number,
                    page.image_path,
                    page.width,
                    page.height,
                    page.visual_index_status.value,
                    page.text_content,
                    page.created_at,
                ),
            )
            row = cur.fetchone()
            conn.commit()
        assert row is not None
        return _row_to_page(row)

    def get_page(self, page_id: UUID) -> Page | None:
        query = """
            SELECT id, document_id, page_number, image_path, width, height,
                   visual_index_status, text_content, created_at
            FROM pages
            WHERE id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (page_id,))
            row = cur.fetchone()
        return _row_to_page(row) if row is not None else None

    def get_page_by_number(self, document_id: UUID, page_number: int) -> Page | None:
        query = """
            SELECT id, document_id, page_number, image_path, width, height,
                   visual_index_status, text_content, created_at
            FROM pages
            WHERE document_id = %s AND page_number = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (document_id, page_number))
            row = cur.fetchone()
        return _row_to_page(row) if row is not None else None

    def list_pages(self, document_id: UUID) -> list[Page]:
        query = """
            SELECT id, document_id, page_number, image_path, width, height,
                   visual_index_status, text_content, created_at
            FROM pages
            WHERE document_id = %s
            ORDER BY page_number ASC
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (document_id,))
            rows = cur.fetchall()
        return [_row_to_page(row) for row in rows]

    def list_ready_pages(
        self,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[tuple[Document, Page]]:
        if document_ids:
            query = """
                SELECT d.id, d.filename, d.content_sha256, d.mime_type, d.file_size_bytes,
                       d.page_count, d.status, d.error_message, d.created_at, d.updated_at,
                       p.id, p.document_id, p.page_number, p.image_path, p.width, p.height,
                       p.visual_index_status, p.text_content, p.created_at
                FROM pages p
                JOIN documents d ON d.id = p.document_id
                WHERE d.status = %s AND d.id = ANY(%s)
                ORDER BY d.id ASC, p.page_number ASC
            """
            params: tuple[Any, ...] = (DocumentStatus.READY.value, list(document_ids))
        else:
            query = """
                SELECT d.id, d.filename, d.content_sha256, d.mime_type, d.file_size_bytes,
                       d.page_count, d.status, d.error_message, d.created_at, d.updated_at,
                       p.id, p.document_id, p.page_number, p.image_path, p.width, p.height,
                       p.visual_index_status, p.text_content, p.created_at
                FROM pages p
                JOIN documents d ON d.id = p.document_id
                WHERE d.status = %s
                ORDER BY d.id ASC, p.page_number ASC
            """
            params = (DocumentStatus.READY.value,)

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
        return [(_row_to_document(row[:10]), _row_to_page(row[10:])) for row in rows]

    def create_job(self, job: IngestionJob) -> IngestionJob:
        query = """
            INSERT INTO ingestion_jobs (
                id, document_id, status, progress_current, progress_total,
                error_message, started_at, finished_at, created_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, document_id, status, progress_current, progress_total,
                      error_message, started_at, finished_at, created_at, updated_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                query,
                (
                    job.id,
                    job.document_id,
                    job.status.value,
                    job.progress_current,
                    job.progress_total,
                    job.error_message,
                    job.started_at,
                    job.finished_at,
                    job.created_at,
                    job.updated_at,
                ),
            )
            row = cur.fetchone()
            conn.commit()
        assert row is not None
        return _row_to_job(row)

    def get_job(self, job_id: UUID) -> IngestionJob | None:
        query = """
            SELECT id, document_id, status, progress_current, progress_total,
                   error_message, started_at, finished_at, created_at, updated_at
            FROM ingestion_jobs
            WHERE id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (job_id,))
            row = cur.fetchone()
        return _row_to_job(row) if row is not None else None

    def get_latest_job_for_document(self, document_id: UUID) -> IngestionJob | None:
        query = """
            SELECT id, document_id, status, progress_current, progress_total,
                   error_message, started_at, finished_at, created_at, updated_at
            FROM ingestion_jobs
            WHERE document_id = %s
            ORDER BY created_at DESC
            LIMIT 1
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (document_id,))
            row = cur.fetchone()
        return _row_to_job(row) if row is not None else None

    def update_job(
        self,
        job_id: UUID,
        *,
        status: JobStatus | None = None,
        progress_current: int | None = None,
        progress_total: int | None = None,
        error_message: str | None = None,
        clear_error: bool = False,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        updated_at: datetime | None = None,
    ) -> IngestionJob:
        now = updated_at or datetime.now(UTC)
        existing = self.get_job(job_id)
        if existing is None:
            raise NotFoundError(f"Ingestion job '{job_id}' was not found.")

        next_status = status or existing.status
        next_current = (
            progress_current if progress_current is not None else existing.progress_current
        )
        next_total = progress_total if progress_total is not None else existing.progress_total
        next_error = (
            None
            if clear_error
            else (error_message if error_message is not None else existing.error_message)
        )
        next_started = started_at if started_at is not None else existing.started_at
        next_finished = finished_at if finished_at is not None else existing.finished_at

        query = """
            UPDATE ingestion_jobs
            SET status = %s,
                progress_current = %s,
                progress_total = %s,
                error_message = %s,
                started_at = %s,
                finished_at = %s,
                updated_at = %s
            WHERE id = %s
            RETURNING id, document_id, status, progress_current, progress_total,
                      error_message, started_at, finished_at, created_at, updated_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                query,
                (
                    next_status.value,
                    next_current,
                    next_total,
                    next_error,
                    next_started,
                    next_finished,
                    now,
                    job_id,
                ),
            )
            row = cur.fetchone()
            conn.commit()
        if row is None:
            raise NotFoundError(f"Ingestion job '{job_id}' was not found.")
        return _row_to_job(row)

    def create_history_entry(self, entry: QueryHistoryEntry) -> QueryHistoryEntry:
        doc_ids_json = json.dumps([str(d) for d in entry.document_ids])
        citations_json = json.dumps(
            [
                {
                    "document_id": str(c.document_id),
                    "filename": c.filename,
                    "page_id": str(c.page_id),
                    "page_number": c.page_number,
                }
                for c in entry.citations
            ]
        )
        evidence_json = json.dumps(
            [
                {
                    "document_id": str(e.document_id),
                    "filename": e.filename,
                    "page_id": str(e.page_id),
                    "page_number": e.page_number,
                    "score": e.score,
                    "retrieval_method": e.retrieval_method.value,
                    "matched_text": e.matched_text,
                }
                for e in entry.evidence
            ]
        )
        query = """
            INSERT INTO query_history (
                id, query, kind, mode, result_limit, document_ids_json, status,
                answer, message, citations_json, evidence_json, is_mock_retrieval,
                retrieval_method, provider_name, model_name, created_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s::jsonb, %s,
                %s, %s, %s::jsonb, %s::jsonb, %s,
                %s, %s, %s, %s
            )
            RETURNING id, query, kind, mode, result_limit, document_ids_json, status,
                      answer, message, citations_json, evidence_json, is_mock_retrieval,
                      retrieval_method, provider_name, model_name, created_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                query,
                (
                    entry.id,
                    entry.query,
                    entry.kind.value,
                    entry.mode.value,
                    entry.result_limit,
                    doc_ids_json,
                    entry.status,
                    entry.answer,
                    entry.message,
                    citations_json,
                    evidence_json,
                    entry.is_mock_retrieval,
                    entry.retrieval_method.value,
                    entry.provider_name,
                    entry.model_name,
                    entry.created_at,
                ),
            )
            row = cur.fetchone()
            conn.commit()
        assert row is not None
        return _row_to_history(row)

    def list_history(self, *, limit: int = 30, offset: int = 0) -> list[QueryHistoryEntry]:
        query = """
            SELECT id, query, kind, mode, result_limit, document_ids_json, status,
                   answer, message, citations_json, evidence_json, is_mock_retrieval,
                   retrieval_method, provider_name, model_name, created_at
            FROM query_history
            ORDER BY created_at DESC
            LIMIT %s OFFSET %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (limit, offset))
            rows = cur.fetchall()
        return [_row_to_history(row) for row in rows]

    def get_history_entry(self, entry_id: UUID) -> QueryHistoryEntry | None:
        query = """
            SELECT id, query, kind, mode, result_limit, document_ids_json, status,
                   answer, message, citations_json, evidence_json, is_mock_retrieval,
                   retrieval_method, provider_name, model_name, created_at
            FROM query_history
            WHERE id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, (entry_id,))
            row = cur.fetchone()
        return _row_to_history(row) if row is not None else None

    def delete_history_entry(self, entry_id: UUID) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM query_history WHERE id = %s", (entry_id,))
            deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    def clear_history(self) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM query_history")
            deleted = cur.rowcount
            conn.commit()
        return int(deleted)
