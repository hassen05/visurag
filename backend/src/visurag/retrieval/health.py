"""Qdrant readiness probe adapter."""

from __future__ import annotations

import httpx

from visurag.domain.health import DependencyStatus, HealthStatus


class QdrantHealthProbe:
    """Checks Qdrant readiness via its /readyz HTTP endpoint."""

    name = "qdrant"

    def __init__(
        self,
        qdrant_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 3.0,
    ) -> None:
        self._ready_url = f"{qdrant_url.rstrip('/')}/readyz"
        self._headers = {"api-key": api_key} if api_key else {}
        self._timeout_seconds = timeout_seconds

    def check(self) -> DependencyStatus:
        try:
            response = httpx.get(
                self._ready_url,
                headers=self._headers,
                timeout=self._timeout_seconds,
            )
            if response.status_code == 200:
                return DependencyStatus(name=self.name, status=HealthStatus.OK)
            return DependencyStatus(
                name=self.name,
                status=HealthStatus.UNAVAILABLE,
                detail=f"Qdrant returned status {response.status_code}",
            )
        except Exception:
            return DependencyStatus(
                name=self.name,
                status=HealthStatus.UNAVAILABLE,
                detail="Qdrant connection failed",
            )
