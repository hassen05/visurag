"""PostgreSQL readiness probe adapter."""

from __future__ import annotations

import psycopg

from visurag.domain.health import DependencyStatus, HealthStatus


class PostgresHealthProbe:
    """Checks PostgreSQL reachability with a short bounded timeout."""

    name = "postgres"

    def __init__(self, database_url: str, timeout_seconds: float = 3.0) -> None:
        self._database_url = database_url
        self._timeout_seconds = max(1, int(round(timeout_seconds)))

    def check(self) -> DependencyStatus:
        try:
            with (
                psycopg.connect(
                    self._database_url,
                    connect_timeout=self._timeout_seconds,
                ) as conn,
                conn.cursor() as cur,
            ):
                cur.execute("SELECT 1")
                cur.fetchone()
            return DependencyStatus(name=self.name, status=HealthStatus.OK)
        except Exception:
            return DependencyStatus(
                name=self.name,
                status=HealthStatus.UNAVAILABLE,
                detail="PostgreSQL connection failed",
            )
