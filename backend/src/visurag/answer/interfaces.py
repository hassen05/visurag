"""Pure interface for replaceable multimodal vision answer providers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from visurag.domain.models import AnswerEvidencePage, ProviderAnswerOutput


class VisionAnswerProvider(Protocol):
    """Generates a grounded answer with citations strictly from provided page images."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str | None: ...

    @property
    def is_configured(self) -> bool:
        """True if this provider can accept answer requests (credentials & model ready)."""
        ...

    @property
    def is_mock(self) -> bool:
        """True only for deterministic test/demo providers."""
        ...

    def generate_answer(
        self,
        *,
        query: str,
        evidence_pages: Sequence[AnswerEvidencePage],
    ) -> ProviderAnswerOutput:
        """Answer `query` strictly from `evidence_pages` and return structured citations."""
        ...
