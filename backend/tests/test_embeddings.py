"""Tests for visual embedding provider adapters (mock and ColQwen/ColPali)."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
import pytest
from PIL import Image

from visurag.config import Settings
from visurag.domain.errors import EmbeddingProviderError
from visurag.embeddings import (
    ColQwenEmbeddingProvider,
    JinaVisualEmbeddingProvider,
    MockVisualEmbeddingProvider,
    create_embedding_provider,
)


def _make_png_bytes(color: tuple[int, int, int] = (20, 120, 200)) -> bytes:
    img = Image.new("RGB", (64, 48), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeProcessor:
    def __init__(self) -> None:
        self.image_batch_sizes: list[int] = []
        self.queries_seen: list[str] = []

    def process_images(self, images: list[Image.Image]) -> dict[str, Any]:
        self.image_batch_sizes.append(len(images))
        return {"batch_count": len(images)}

    def process_queries(self, queries: list[str]) -> dict[str, Any]:
        self.queries_seen.extend(queries)
        return {"batch_count": len(queries)}


class _FakeModel:
    def __init__(self, dim: int = 8, tokens: int = 3) -> None:
        self._dim = dim
        self._tokens = tokens

    def __call__(self, *, batch_count: int) -> list[list[list[float]]]:
        return [
            [[float(i + t + d) for d in range(self._dim)] for t in range(self._tokens)]
            for i in range(batch_count)
        ]


def test_mock_provider_is_deterministic_and_labeled_mock() -> None:
    provider = MockVisualEmbeddingProvider(
        embedding_dim=16, page_token_count=6, query_token_count=3
    )
    assert provider.provider_name == "mock"
    assert provider.is_mock is True
    assert provider.embedding_dim == 16

    img_a = _make_png_bytes((255, 0, 0))
    img_b = _make_png_bytes((0, 255, 0))
    batch = provider.embed_pages([img_a, img_b])
    repeat = provider.embed_pages([img_a])

    assert len(batch) == 2
    assert len(batch[0]) == 6
    assert len(batch[0][0]) == 16
    assert batch[0] == repeat[0]
    assert batch[0] != batch[1]

    q_vec = provider.embed_query("annual energy production")
    assert len(q_vec) == 3
    assert len(q_vec[0]) == 16
    assert q_vec == provider.embed_query("  ANNUAL energy production ")

    with pytest.raises(EmbeddingProviderError):
        provider.embed_pages([b""])
    with pytest.raises(EmbeddingProviderError):
        provider.embed_query("   ")


def test_colqwen_adapter_batches_images_and_decodes_pngs() -> None:
    processor = _FakeProcessor()
    model = _FakeModel(dim=8, tokens=3)
    provider = ColQwenEmbeddingProvider(
        provider_name="colqwen",
        model_name="vidore/colqwen2-v1.0",
        device="cpu",
        batch_size=2,
        model=model,
        processor=processor,
    )

    assert provider.provider_name == "colqwen"
    assert provider.is_mock is False
    assert provider.batch_size == 2

    images = [_make_png_bytes((i * 40, 10, 10)) for i in range(5)]
    vectors = provider.embed_pages(images)

    assert len(vectors) == 5
    assert processor.image_batch_sizes == [2, 2, 1]
    assert provider.embedding_dim == 8
    assert len(vectors[0]) == 3
    assert len(vectors[0][0]) == 8

    query_vectors = provider.embed_query("revenue breakdown chart")
    assert processor.queries_seen == ["revenue breakdown chart"]
    assert len(query_vectors) == 3
    assert len(query_vectors[0]) == 8


def test_colqwen_adapter_errors_cleanly_when_optional_deps_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = ColQwenEmbeddingProvider(provider_name="colqwen", device="cpu")
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"torch", "colpali_engine", "colpali_engine.models"}:
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(EmbeddingProviderError, match="visual-models"):
        provider.embed_query("test query")


def test_embedding_provider_factory_selects_configured_adapter() -> None:
    mock_provider = create_embedding_provider(Settings(_env_file=None, embedding_provider="mock"))
    assert isinstance(mock_provider, MockVisualEmbeddingProvider)
    assert mock_provider.is_mock is True

    colqwen = create_embedding_provider(
        Settings(
            _env_file=None,
            embedding_provider="colqwen",
            embedding_model="vidore/colqwen2-v1.0",
            embedding_device="cpu",
            embedding_batch_size=2,
        )
    )
    assert isinstance(colqwen, ColQwenEmbeddingProvider)
    assert colqwen.is_mock is False
    assert colqwen.batch_size == 2

    jina = create_embedding_provider(
        Settings(
            _env_file=None,
            embedding_provider="jina",
            embedding_model="vidore/colqwen2-v1.0",
            embedding_api_key="jina-test-key",
            embedding_batch_size=3,
        )
    )
    assert isinstance(jina, JinaVisualEmbeddingProvider)
    assert jina.is_mock is False
    # Auto-switches away from local ColQwen default model to jina-embeddings-v4
    assert jina.model_name == "jina-embeddings-v4"
    assert jina.batch_size == 3


def test_jina_provider_batches_multivector_pages_and_queries() -> None:
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": body,
            }
        )
        data = [
            {
                "index": idx,
                "embeddings": [
                    [float(idx + 1), 0.25, 0.5, 0.75],
                    [0.1, float(idx + 2), 0.3, 0.4],
                ],
            }
            for idx in range(len(body["input"]))
        ]
        return httpx.Response(200, json={"data": data})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = JinaVisualEmbeddingProvider(
        api_key="jina-secret-token",
        model_name="jina-embeddings-v4",
        batch_size=2,
        client=client,
    )

    imgs = [_make_png_bytes((10, 20, 30)), _make_png_bytes((40, 50, 60)), _make_png_bytes()]
    page_vectors = provider.embed_pages(imgs)

    assert len(page_vectors) == 3
    assert provider.embedding_dim == 4
    assert len(captured_requests) == 2
    assert [len(req["body"]["input"]) for req in captured_requests] == [2, 1]
    assert all(req["auth"] == "Bearer jina-secret-token" for req in captured_requests)
    assert all(req["body"]["task"] == "retrieval.passage" for req in captured_requests)
    assert all(req["body"]["return_multivector"] is True for req in captured_requests)
    first_data_uri = captured_requests[0]["body"]["input"][0]["image"]
    assert first_data_uri.startswith("data:image/png;base64,")
    assert base64.b64decode(first_data_uri.split(",", 1)[1]) == imgs[0]

    query_vec = provider.embed_query("solar generation chart")
    assert len(query_vec) == 2
    assert len(query_vec[0]) == 4
    assert captured_requests[-1]["body"]["task"] == "retrieval.query"
    assert captured_requests[-1]["body"]["input"] == [{"text": "solar generation chart"}]


def test_jina_provider_handles_dense_fallback_and_sanitizes_errors() -> None:
    secret = "jina-super-secret-key"

    # Dense single-vector fallback wraps as a 1-token multivector
    def dense_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})

    dense_provider = JinaVisualEmbeddingProvider(
        api_key=secret,
        return_multivector=False,
        client=httpx.Client(transport=httpx.MockTransport(dense_handler)),
    )
    vec = dense_provider.embed_query("revenue table")
    assert vec == [[0.1, 0.2, 0.3]]
    assert dense_provider.embedding_dim == 3

    # HTTP 401 never leaks the API key
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": f"Bad key {secret}"})

    err_provider = JinaVisualEmbeddingProvider(
        api_key=secret,
        client=httpx.Client(transport=httpx.MockTransport(err_handler)),
    )
    with pytest.raises(EmbeddingProviderError) as exc_info:
        err_provider.embed_query("test")
    assert secret not in str(exc_info.value)

    # Missing API key raises actionable error
    missing_key_provider = JinaVisualEmbeddingProvider(api_key=None)
    with pytest.raises(EmbeddingProviderError, match="VISURAG_EMBEDDING_API_KEY"):
        missing_key_provider.embed_query("test")

    # HTTP 429 retries cleanly and succeeds on retry
    attempts = {"count": 0}

    def retry_handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"data": [{"index": 0, "embeddings": [[0.5, 0.5]]}]})

    retry_provider = JinaVisualEmbeddingProvider(
        api_key=secret,
        max_rate_limit_retries=2,
        retry_base_delay_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(retry_handler)),
    )
    assert retry_provider.embed_query("retry test") == [[0.5, 0.5]]
    assert attempts["count"] == 2
