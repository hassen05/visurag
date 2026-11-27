"""Domain models for service health and readiness."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class HealthStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class DependencyStatus:
    """Result of checking a single infrastructure dependency."""

    name: str
    status: HealthStatus
    detail: str | None = None


@dataclass(frozen=True)
class ReadinessReport:
    """Aggregated readiness report across all configured dependencies."""

    status: HealthStatus
    dependencies: tuple[DependencyStatus, ...]

    @property
    def is_ready(self) -> bool:
        return self.status == HealthStatus.OK
