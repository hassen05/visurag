"""RQ worker entrypoint for asynchronous PDF ingestion jobs."""

from __future__ import annotations

import logging

import redis
from rq import Queue, Worker

from visurag.config import get_settings
from visurag.database.postgres import PostgresMetadataRepository
from visurag.logging_config import configure_logging

logger = logging.getLogger(__name__)


def run_worker() -> None:
    """Ensure metadata schema and start the RQ worker bound to the ingestion queue."""
    settings = get_settings()
    configure_logging(settings.log_level)

    repository = PostgresMetadataRepository(settings.database_url)
    repository.ensure_schema()

    connection = redis.Redis.from_url(settings.redis_url)
    queue = Queue(settings.rq_queue_name, connection=connection)

    logger.info("Starting VisuRAG RQ worker on queue '%s'", settings.rq_queue_name)
    worker = Worker([queue], connection=connection)
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    run_worker()
