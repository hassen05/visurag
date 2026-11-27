"""ColQwen2 / ColPali visual embedding provider adapter.

Requires the optional `visual-models` dependency group (`torch`, `colpali-engine`, `transformers`)
when loading real model weights. Model/processor instances can also be injected for unit tests.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from typing import Any

from PIL import Image

from visurag.domain.errors import EmbeddingProviderError
from visurag.domain.models import MultiVector

logger = logging.getLogger(__name__)


class ColQwenEmbeddingProvider:
    """Adapter for ColQwen2 / ColPali late-interaction multivector models."""

    def __init__(
        self,
        *,
        provider_name: str = "colqwen",
        model_name: str = "vidore/colqwen2-v1.0",
        device: str = "cpu",
        batch_size: int = 4,
        embedding_dim: int = 128,
        model: Any | None = None,
        processor: Any | None = None,
    ) -> None:
        if provider_name not in {"colqwen", "colpali"}:
            raise ValueError(f"Unsupported visual embedding provider: {provider_name}")
        if device not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported embedding device: {device}")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        self._provider_name = provider_name
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._embedding_dim = embedding_dim
        self._model = model
        self._processor = processor

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def device(self) -> str:
        return self._device

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def is_mock(self) -> bool:
        return False

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor

        try:
            import torch
            from colpali_engine.models import ColPali, ColPaliProcessor, ColQwen2, ColQwen2Processor
        except ImportError as exc:
            raise EmbeddingProviderError(
                f"Provider '{self._provider_name}' requires optional visual model dependencies. "
                "Install with: pip install -e '.[visual-models]'"
            ) from exc

        if self._device == "cuda" and not torch.cuda.is_available():
            raise EmbeddingProviderError(
                "VISURAG_EMBEDDING_DEVICE is set to 'cuda', but CUDA is not available."
            )

        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        logger.info(
            "Loading visual embedding model '%s' (%s) on %s",
            self._model_name,
            self._provider_name,
            self._device,
        )
        try:
            if self._provider_name == "colqwen":
                model_cls, proc_cls = ColQwen2, ColQwen2Processor
            else:
                model_cls, proc_cls = ColPali, ColPaliProcessor

            model = model_cls.from_pretrained(self._model_name, torch_dtype=dtype)
            model = model.to(self._device).eval()
            processor = proc_cls.from_pretrained(self._model_name)
        except Exception as exc:
            raise EmbeddingProviderError(
                f"Failed to load visual embedding model '{self._model_name}'."
            ) from exc

        self._model = model
        self._processor = processor
        return model, processor

    def _decode_images(self, page_images: Sequence[bytes]) -> list[Image.Image]:
        decoded: list[Image.Image] = []
        for raw in page_images:
            if not raw:
                raise EmbeddingProviderError("Cannot embed an empty page image.")
            try:
                with Image.open(io.BytesIO(raw)) as img:
                    decoded.append(img.convert("RGB"))
            except Exception as exc:
                raise EmbeddingProviderError("Failed to decode rendered page image.") from exc
        return decoded

    @staticmethod
    def _to_multivectors(raw_embeddings: Any) -> list[MultiVector]:
        """Convert a batch tensor or nested sequence (B, T, D) into plain Python floats."""
        if hasattr(raw_embeddings, "detach"):
            raw_embeddings = raw_embeddings.detach().cpu().float().tolist()
        elif hasattr(raw_embeddings, "tolist"):
            raw_embeddings = raw_embeddings.tolist()

        result: list[MultiVector] = []
        for item in raw_embeddings:
            tokens: MultiVector = [[float(v) for v in token] for token in item]
            result.append(tokens)
        return result

    def _run_model(self, model: Any, batch_inputs: Any) -> Any:
        if hasattr(batch_inputs, "to"):
            batch_inputs = batch_inputs.to(self._device)
        try:
            import torch

            ctx = torch.no_grad()
        except ImportError:
            from contextlib import nullcontext

            ctx = nullcontext()

        with ctx:
            return model(**batch_inputs)

    def embed_pages(self, page_images: Sequence[bytes]) -> list[MultiVector]:
        if not page_images:
            return []

        model, processor = self._ensure_loaded()
        all_vectors: list[MultiVector] = []

        for start in range(0, len(page_images), self._batch_size):
            batch_bytes = page_images[start : start + self._batch_size]
            pil_images = self._decode_images(batch_bytes)
            try:
                batch_inputs = processor.process_images(pil_images)
                outputs = self._run_model(model, batch_inputs)
                batch_vectors = self._to_multivectors(outputs)
            except EmbeddingProviderError:
                raise
            except Exception as exc:
                raise EmbeddingProviderError(
                    "Visual embedding model failed during page encoding."
                ) from exc
            all_vectors.extend(batch_vectors)

        if all_vectors and all_vectors[0]:
            self._embedding_dim = len(all_vectors[0][0])
        return all_vectors

    def embed_query(self, query: str) -> MultiVector:
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingProviderError("Cannot embed an empty query.")

        model, processor = self._ensure_loaded()
        try:
            batch_inputs = processor.process_queries([cleaned])
            outputs = self._run_model(model, batch_inputs)
            vectors = self._to_multivectors(outputs)
        except EmbeddingProviderError:
            raise
        except Exception as exc:
            raise EmbeddingProviderError(
                "Visual embedding model failed during query encoding."
            ) from exc

        if not vectors or not vectors[0]:
            raise EmbeddingProviderError("Visual embedding model returned empty query vectors.")
        self._embedding_dim = len(vectors[0][0])
        return vectors[0]
