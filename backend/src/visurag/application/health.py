"""Application service for checking dependency readiness."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from visurag.domain.health import DependencyStatus, HealthStatus, ReadinessReport

logger = logging.getLogger(__name__)


class DependencyProbe(Protocol):
    """Interface implemented by infrastructure readiness probes."""

    name: str

    def check(self) -> DependencyStatus:
        """Check whether the dependency is reachable and ready."""
        ...


class HealthService:
    """Evaluates dependency readiness through explicit probe interfaces."""

    def __init__(self, probes: Sequence[DependencyProbe]) -> None:
        self._probes = tuple(probes)

    def check_readiness(self) -> ReadinessReport:
        results: list[DependencyStatus] = []
        for probe in self._probes:
            try:
                status = probe.check()
            except Exception:
                logger.warning("Readiness probe failed unexpectedly for %s", probe.name)
                status = DependencyStatus(
                    name=probe.name,
                    status=HealthStatus.UNAVAILABLE,
                    detail="Dependency check failed",
                )
            results.append(status)

        overall = (
            HealthStatus.OK
            if all(item.status == HealthStatus.OK for item in results)
            else HealthStatus.UNAVAILABLE
        )
        return ReadinessReport(status=overall, dependencies=tuple(results))
