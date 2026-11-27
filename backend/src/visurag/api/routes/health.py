"""Health check HTTP routes (/health/live and /health/ready)."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from visurag import __version__
from visurag.application.health import HealthService
from visurag.domain.health import HealthStatus

router = APIRouter(prefix="/health", tags=["health"])


class LivenessResponse(BaseModel):
    status: HealthStatus
    service: str
    version: str


class DependencyHealthResponse(BaseModel):
    name: str
    status: HealthStatus
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: HealthStatus
    dependencies: list[DependencyHealthResponse]


@router.get("/live", response_model=LivenessResponse)
def health_live() -> LivenessResponse:
    """Liveness endpoint indicating the API process is running."""
    return LivenessResponse(
        status=HealthStatus.OK,
        service="visurag-api",
        version=__version__,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
def health_ready(request: Request) -> JSONResponse:
    """Readiness endpoint verifying core infrastructure dependencies."""
    health_service: HealthService = request.app.state.health_service
    report = health_service.check_readiness()
    payload = ReadinessResponse(
        status=report.status,
        dependencies=[
            DependencyHealthResponse(
                name=dep.name,
                status=dep.status,
                detail=dep.detail,
            )
            for dep in report.dependencies
        ],
    )
    http_status = status.HTTP_200_OK if report.is_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump())
