"""Qdrant multivector store adapter using MaxSim late-interaction retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from visurag.domain.errors import VectorStoreError
from visurag.domain.models import MultiVector, PageVectorRecord, VectorMatch


class QdrantVectorStore:
    """Stores page-level multivectors and minimal identifier payloads in Qdrant.

    Image bytes and local filesystem paths are NEVER placed in vector payloads.
    """

    def __init__(
        self,
        *,
        collection_name: str,
        qdrant_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        client: QdrantClient | None = None,
    ) -> None:
        if client is None and qdrant_url is None:
            raise ValueError("Either 'qdrant_url' or 'client' must be provided.")
        self._client = client
        self._qdrant_url = qdrant_url
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._is_remote = client is None
        self._collection_name = collection_name

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(
                url=self._qdrant_url,
                api_key=self._api_key,
                timeout=self._timeout_seconds,
            )
        return self._client

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def ensure_collection(self, vector_dim: int) -> None:
        if vector_dim < 1:
            raise VectorStoreError("Vector dimension must be positive.")
        client = self._get_client()
        try:
            if client.collection_exists(self._collection_name):
                return
            client.create_collection(
                collection_name=self._collection_name,
                vectors_config=qmodels.VectorParams(
                    size=vector_dim,
                    distance=qmodels.Distance.COSINE,
                    multivector_config=qmodels.MultiVectorConfig(
                        comparator=qmodels.MultiVectorComparator.MAX_SIM
                    ),
                ),
            )
            if self._is_remote:
                with suppress(Exception):
                    client.create_payload_index(
                        collection_name=self._collection_name,
                        field_name="document_id",
                        field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Failed to initialize Qdrant multivector collection.") from exc

    def upsert_page_vectors(self, records: Sequence[PageVectorRecord]) -> None:
        if not records:
            return
        client = self._get_client()
        try:
            points = [
                qmodels.PointStruct(
                    id=str(record.page_id),
                    vector=record.vectors,
                    payload={
                        "document_id": str(record.document_id),
                        "page_id": str(record.page_id),
                        "page_number": int(record.page_number),
                    },
                )
                for record in records
            ]
            client.upsert(
                collection_name=self._collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError("Failed to upsert page vectors into Qdrant.") from exc

    def search(
        self,
        query_vectors: MultiVector,
        *,
        limit: int = 5,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[VectorMatch]:
        if not query_vectors:
            return []
        client = self._get_client()
        try:
            if not client.collection_exists(self._collection_name):
                return []

            query_filter: qmodels.Filter | None = None
            if document_ids:
                query_filter = qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="document_id",
                            match=qmodels.MatchAny(any=[str(doc_id) for doc_id in document_ids]),
                        )
                    ]
                )

            response = client.query_points(
                collection_name=self._collection_name,
                query=query_vectors,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError("Failed to query Qdrant vector index.") from exc

        matches: list[VectorMatch] = []
        for point in response.points:
            payload = point.payload or {}
            doc_id_raw = payload.get("document_id")
            page_id_raw = payload.get("page_id") or str(point.id)
            page_num_raw = payload.get("page_number")
            if doc_id_raw is None or page_num_raw is None:
                continue
            matches.append(
                VectorMatch(
                    page_id=UUID(str(page_id_raw)),
                    document_id=UUID(str(doc_id_raw)),
                    page_number=int(page_num_raw),
                    score=float(point.score),
                )
            )

        # Deterministic tie-breaking when two pages share an identical ranking score
        matches.sort(key=lambda m: (-m.score, str(m.document_id), m.page_number, str(m.page_id)))
        return matches

    def delete_document_vectors(self, document_id: UUID) -> None:
        client = self._get_client()
        try:
            if not client.collection_exists(self._collection_name):
                return
            client.delete(
                collection_name=self._collection_name,
                points_selector=qmodels.FilterSelector(
                    filter=qmodels.Filter(
                        must=[
                            qmodels.FieldCondition(
                                key="document_id",
                                match=qmodels.MatchValue(value=str(document_id)),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError("Failed to delete document vectors from Qdrant.") from exc
