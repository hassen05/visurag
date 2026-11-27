"""Factory for instantiating the configured VisionAnswerProvider adapter."""

from __future__ import annotations

from visurag.answer.interfaces import VisionAnswerProvider
from visurag.answer.providers import (
    GeminiVisionAnswerProvider,
    MockVisionAnswerProvider,
    UnconfiguredVisionAnswerProvider,
)
from visurag.config import Settings


def create_answer_provider(settings: Settings) -> VisionAnswerProvider:
    """Create the configured VisionAnswerProvider from application settings."""
    provider = settings.answer_provider
    model = settings.answer_model.strip() or None
    api_key = (
        settings.answer_api_key.get_secret_value().strip()
        if settings.answer_api_key is not None
        else ""
    )

    if provider == "none":
        return UnconfiguredVisionAnswerProvider(provider_name="none", model_name=model)

    if provider == "mock":
        return MockVisionAnswerProvider(model_name=model or "mock-vision-answer-v1")

    if provider == "gemini":
        if not api_key:
            return UnconfiguredVisionAnswerProvider(
                provider_name="gemini",
                model_name=model or GeminiVisionAnswerProvider.DEFAULT_MODEL,
                reason=(
                    "Gemini answer provider is selected, but VISURAG_ANSWER_API_KEY is not set."
                ),
            )
        return GeminiVisionAnswerProvider(
            api_key=api_key,
            model_name=model or GeminiVisionAnswerProvider.DEFAULT_MODEL,
            timeout_seconds=settings.request_timeout_seconds,
        )

    return UnconfiguredVisionAnswerProvider(
        provider_name=provider,
        model_name=model,
        reason=(
            f"Vision answer provider '{provider}' adapter is not implemented yet. "
            "Supported providers: 'gemini', 'mock', 'none'."
        ),
    )
