"""Cloud Jina Embeddings v4 multimodal visual embedding adapter via httpx.

Uses https://api.jina.ai/v1/embeddings with `return_multivector=true` (128-dim late-interaction
multivectors compatible with Qdrant MaxSim) and asymmetric tasks (`retrieval.passage` for PDF
page PNGs and `retrieval.query` for search queries). Requires zero local GPU or model weights.
"""

from __future__ import annotations

import base64
import io
import time
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

import httpx
from PIL import Image

from visurag.domain.errors import EmbeddingProviderError
from visurag.domain.models import MultiVector


class JinaVisualEmbeddingProvider:
    """Cloud multimodal embedding provider backed by Jina Embeddings API."""

    DEFAULT_BASE_URL = "https://api.jina.ai/v1/embeddings"
    DEFAULT_MODEL = "jina-embeddings-v4"

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str | None = None,
        batch_size: int = 4,
        return_multivector: bool = True,
        timeout_seconds: float = 30.0,
        base_url: str = DEFAULT_BASE_URL,
        max_rate_limit_retries: int = 5,
        retry_base_delay_seconds: float = 10.0,
        max_image_side: int = 1024,
        client: httpx.Client | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        resolved_model = (model_name or self.DEFAULT_MODEL).strip()
        # If the user switched provider to 'jina' without changing the local ColQwen default model,
        # default cleanly to jina-embeddings-v4.
        if resolved_model.startswith("vidore/"):
            resolved_model = self.DEFAULT_MODEL
        self._model_name = resolved_model
        self._batch_size = batch_size
        self._return_multivector = return_multivector
        self._timeout_seconds = timeout_seconds
        self._base_url = base_url.rstrip("/")
        self._max_rate_limit_retries = max(0, max_rate_limit_retries)
        self._retry_base_delay_seconds = max(0.0, retry_base_delay_seconds)
        self._max_image_side = max(256, max_image_side)
        self._client = client
        self._embedding_dim = 128

    @property
    def provider_name(self) -> str:
        return "jina"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def is_mock(self) -> bool:
        return False

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise EmbeddingProviderError(
                "Jina visual embedding provider is selected, but VISURAG_EMBEDDING_API_KEY "
                "is not set."
            )
        return self._api_key

    def _post_embeddings(
        self,
        *,
        inputs: list[dict[str, str]],
        task: str,
    ) -> list[MultiVector]:
        api_key = self._require_api_key()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload: dict[str, Any] = {
            "model": self._model_name,
            "task": task,
            "input": inputs,
        }
        if self._return_multivector:
            payload["return_multivector"] = True

        response: httpx.Response | None = None
        for attempt in range(self._max_rate_limit_retries + 1):
            try:
                if self._client is not None:
                    response = self._client.post(
                        self._base_url,
                        headers=headers,
                        json=payload,
                        timeout=self._timeout_seconds,
                    )
                else:
                    with httpx.Client(timeout=self._timeout_seconds) as client:
                        response = client.post(self._base_url, headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                raise EmbeddingProviderError("Jina embedding API request timed out.") from exc
            except httpx.HTTPError as exc:
                raise EmbeddingProviderError("Unable to reach Jina embedding API.") from exc

            if response.status_code == 429 and attempt < self._max_rate_limit_retries:
                retry_after_raw = response.headers.get("retry-after")
                delay = self._retry_base_delay_seconds * (2**attempt)
                if retry_after_raw is not None:
                    with suppress(ValueError):
                        delay = max(delay, float(retry_after_raw))
                time.sleep(min(delay, 60.0))
                continue
            break

        assert response is not None
        if response.status_code in {401, 403}:
            raise EmbeddingProviderError("Jina embedding API rejected authentication credentials.")
        if response.status_code == 429:
            raise EmbeddingProviderError("Jina embedding API rate limit exceeded.")
        if response.status_code >= 400:
            raise EmbeddingProviderError(
                f"Jina embedding API returned HTTP {response.status_code}."
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingProviderError("Jina embedding API returned non-JSON response.") from exc

        return self._parse_response(body, expected_count=len(inputs))

    def _parse_response(self, body: Any, *, expected_count: int) -> list[MultiVector]:
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise EmbeddingProviderError("Jina embedding API response missing 'data' list.")

        items = [item for item in body["data"] if isinstance(item, dict)]
        items.sort(key=lambda item: int(item.get("index", 0)))
        if len(items) != expected_count:
            raise EmbeddingProviderError(
                f"Jina embedding API returned {len(items)} item(s), expected {expected_count}."
            )

        vectors: list[MultiVector] = []
        for item in items:
            raw = item.get("embeddings")
            if raw is None:
                raw = item.get("embedding")
            if not isinstance(raw, list) or not raw:
                raise EmbeddingProviderError("Jina embedding API returned empty embedding vector.")

            # Support both multivector (list[list[float]]) and single dense vector (list[float])
            if isinstance(raw[0], list):
                mv: MultiVector = [[float(v) for v in token] for token in raw]
            else:
                mv = [[float(v) for v in raw]]

            if not mv or not mv[0]:
                raise EmbeddingProviderError("Jina embedding API returned malformed vector shape.")
            self._embedding_dim = len(mv[0])
            vectors.append(mv)

        return vectors

    def _encode_image_data_uri(self, img_bytes: bytes) -> str:
        """Downscale large page images for Jina token efficiency without altering stored PNGs."""
        with suppress(Exception), Image.open(io.BytesIO(img_bytes)) as img:
            rgb = img.convert("RGB")
            if max(rgb.size) > self._max_image_side:
                rgb.thumbnail((self._max_image_side, self._max_image_side))
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85)
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/jpeg;base64,{encoded}"
        encoded = base64.b64encode(img_bytes).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def embed_pages(self, page_images: Sequence[bytes]) -> list[MultiVector]:
        if not page_images:
            return []

        all_vectors: list[MultiVector] = []
        for start in range(0, len(page_images), self._batch_size):
            batch = page_images[start : start + self._batch_size]
            inputs: list[dict[str, str]] = []
            for img_bytes in batch:
                if not img_bytes:
                    raise EmbeddingProviderError("Cannot embed an empty page image.")
                inputs.append({"image": self._encode_image_data_uri(img_bytes)})

            all_vectors.extend(self._post_embeddings(inputs=inputs, task="retrieval.passage"))
        return all_vectors

    def embed_query(self, query: str) -> MultiVector:
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingProviderError("Cannot embed an empty query.")

        results = self._post_embeddings(inputs=[{"text": cleaned}], task="retrieval.query")
        return results[0]
