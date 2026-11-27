"""Tests for /health/live, /health/ready, and HealthService."""

from __future__ import annotations

from fastapi.testclient import TestClient

from visurag import __version__
from visurag.api.app import create_app
from visurag.application.health import HealthService
from visurag.config import Settings
from visurag.domain.health import DependencyStatus, HealthStatus


class StaticProbe:
    def __init__(self, name: str, status: HealthStatus, detail: str | None = None) -> None:
        self.name = name
        self._status = status
        self._detail = detail

    def check(self) -> DependencyStatus:
        return DependencyStatus(name=self.name, status=self._status, detail=self._detail)


class ExplodingProbe:
    name = "postgres"

    def check(self) -> DependencyStatus:
        raise RuntimeError("postgresql://secret_user:secret_pass@/var/private/path")


def _make_client(probes: list[object]) -> TestClient:
    settings = Settings(_env_file=None, env="test")
    app = create_app(settings=settings, health_service=HealthService(probes=probes))
    return TestClient(app)


def test_health_live_returns_ok_and_request_id() -> None:
    client = _make_client([])
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")
    assert response.json() == {
        "status": "ok",
        "service": "visurag-api",
        "version": __version__,
    }


def test_health_ready_returns_200_when_all_dependencies_healthy() -> None:
    client = _make_client(
        [
            StaticProbe("postgres", HealthStatus.OK),
            StaticProbe("redis", HealthStatus.OK),
            StaticProbe("qdrant", HealthStatus.OK),
        ]
    )
    response = client.get("/health/ready")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert [dep["name"] for dep in data["dependencies"]] == ["postgres", "redis", "qdrant"]
    assert all(dep["status"] == "ok" for dep in data["dependencies"])


def test_health_ready_returns_503_when_any_dependency_unavailable() -> None:
    client = _make_client(
        [
            StaticProbe("postgres", HealthStatus.OK),
            StaticProbe("redis", HealthStatus.UNAVAILABLE, detail="Redis connection failed"),
            StaticProbe("qdrant", HealthStatus.OK),
        ]
    )
    response = client.get("/health/ready")

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "unavailable"
    redis_dep = next(dep for dep in data["dependencies"] if dep["name"] == "redis")
    assert redis_dep["status"] == "unavailable"
    assert redis_dep["detail"] == "Redis connection failed"


def test_health_ready_sanitizes_unexpected_probe_exceptions() -> None:
    client = _make_client([ExplodingProbe()])
    response = client.get("/health/ready")

    assert response.status_code == 503
    body = response.text
    assert "secret_user" not in body
    assert "secret_pass" not in body
    assert "/var/private/path" not in body
    data = response.json()
    assert data["dependencies"] == [
        {
            "name": "postgres",
            "status": "unavailable",
            "detail": "Dependency check failed",
        }
    ]
