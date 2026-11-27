"""Non-secret runtime settings endpoint (/api/v1/settings)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from visurag.config import Settings

router = APIRouter(prefix="/api/v1", tags=["settings"])


class PublicSettingsResponse(BaseModel):
    env: str
    embedding_provider: str
    embedding_model: str
    embedding_device: str
    answer_provider: str
    answer_model: str | None = None
    mcp_enabled: bool
    max_upload_size_mb: int
    max_pages_per_document: int
    default_search_limit: int
    max_search_limit: int


@router.get("/settings", response_model=PublicSettingsResponse)
def get_public_settings(request: Request) -> PublicSettingsResponse:
    """Return safe, non-secret runtime configuration metadata for the UI."""
    settings: Settings = request.app.state.settings
    return PublicSettingsResponse(**settings.public_summary())
