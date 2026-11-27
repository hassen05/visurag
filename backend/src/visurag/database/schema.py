"""PostgreSQL schema DDL for VisuRAG metadata tables."""

from __future__ import annotations

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY,
    filename TEXT NOT NULL,
    content_sha256 VARCHAR(64) NOT NULL UNIQUE,
    mime_type VARCHAR(128) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    page_count INTEGER NOT NULL CHECK (page_count >= 0),
    status VARCHAR(32) NOT NULL,
    error_message TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_status_created_at
    ON documents (status, created_at DESC);

CREATE TABLE IF NOT EXISTS pages (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    image_path TEXT NOT NULL,
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    visual_index_status VARCHAR(32) NOT NULL,
    text_content TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    UNIQUE (document_id, page_number)
);

CREATE INDEX IF NOT EXISTS idx_pages_document_page
    ON pages (document_id, page_number ASC);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status VARCHAR(32) NOT NULL,
    progress_current INTEGER NOT NULL CHECK (progress_current >= 0),
    progress_total INTEGER NOT NULL CHECK (progress_total >= 0),
    error_message TEXT NULL,
    started_at TIMESTAMPTZ NULL,
    finished_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_document_created_at
    ON ingestion_jobs (document_id, created_at DESC);

CREATE TABLE IF NOT EXISTS query_history (
    id UUID PRIMARY KEY,
    query TEXT NOT NULL,
    kind VARCHAR(16) NOT NULL,
    mode VARCHAR(16) NOT NULL,
    result_limit INTEGER NOT NULL CHECK (result_limit >= 1),
    document_ids_json JSONB NOT NULL,
    status VARCHAR(32) NOT NULL,
    answer TEXT NULL,
    message TEXT NULL,
    citations_json JSONB NOT NULL,
    evidence_json JSONB NOT NULL,
    is_mock_retrieval BOOLEAN NOT NULL DEFAULT FALSE,
    retrieval_method VARCHAR(32) NOT NULL,
    provider_name TEXT NULL,
    model_name TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_query_history_created_at
    ON query_history (created_at DESC);
"""
