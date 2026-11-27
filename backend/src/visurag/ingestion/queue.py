"""Asynchronous ingestion job queue interfaces and Redis/RQ adapter."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from uuid import UUID

import redis
from rq import Queue

from visurag.ingestion.interfaces import JobQueue


class RqJobQueue(JobQueue):
    """Redis + RQ implementation of JobQueue."""

    def __init__(
        self,
        redis_url: str,
        queue_name: str = "visurag_ingestion",
        job_timeout_seconds: int = 1800,
    ) -> None:
        self._redis_url = redis_url
        self._queue_name = queue_name
        self._job_timeout_seconds = job_timeout_seconds

    def enqueue_ingestion(self, document_id: UUID, job_id: UUID) -> str:
        connection = redis.Redis.from_url(self._redis_url)
        try:
            queue = Queue(self._queue_name, connection=connection)
            rq_job = queue.enqueue(
                "visurag.ingestion.tasks.process_ingestion_job",
                str(document_id),
                str(job_id),
                job_id=str(job_id),
                job_timeout=self._job_timeout_seconds,
            )
            return str(rq_job.id)
        finally:
            connection.close()


class InMemoryJobQueue:
    """Deterministic in-memory queue for tests (supports manual draining or auto-run)."""

    def __init__(
        self,
        handler: Callable[[UUID, UUID], object] | None = None,
        *,
        auto_run: bool = False,
    ) -> None:
        self._handler = handler
        self._auto_run = auto_run
        self._pending: deque[tuple[UUID, UUID]] = deque()
        self.enqueued: list[tuple[UUID, UUID]] = []

    def set_handler(self, handler: Callable[[UUID, UUID], object]) -> None:
        self._handler = handler

    def enqueue_ingestion(self, document_id: UUID, job_id: UUID) -> str:
        self.enqueued.append((document_id, job_id))
        if self._auto_run and self._handler is not None:
            self._handler(document_id, job_id)
        else:
            self._pending.append((document_id, job_id))
        return str(job_id)

    def drain(self) -> int:
        """Process all pending queued jobs in FIFO order."""
        if self._handler is None:
            raise RuntimeError("No handler configured for InMemoryJobQueue.")
        processed = 0
        while self._pending:
            document_id, job_id = self._pending.popleft()
            self._handler(document_id, job_id)
            processed += 1
        return processed
