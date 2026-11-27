"""Vision answer provider adapters (Unconfigured, Mock, and Gemini REST via httpx)."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from typing import Any

import httpx

from visurag.domain.errors import AnswerProviderError
from visurag.domain.models import AnswerEvidencePage, ProviderAnswerOutput, RawCitation

GROUNDED_SYSTEM_INSTRUCTION = (
    "You are a grounded document evidence assistant for VisuRAG. "
    "Answer the user's question ONLY using facts directly visible in the provided PDF page images. "
    "Rules:\n"
    "1. Never invent document names, page numbers, chart labels, numbers, or units.\n"
    "2. If the provided page images do not clearly contain the information needed to answer, "
    "set sufficient_evidence=false, answer='', citations=[], and explain briefly in reason.\n"
    "3. Whenever sufficient_evidence=true, include at least one citation in `citations` using "
    "the EXACT page_id, document_id, filename, and 1-based page_number shown in the page header.\n"
    "4. Keep the answer concise, factual, and strictly faithful to the visual evidence."
)

GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "sufficient_evidence": {"type": "BOOLEAN"},
        "answer": {"type": "STRING"},
        "reason": {"type": "STRING"},
        "citations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "page_id": {"type": "STRING"},
                    "document_id": {"type": "STRING"},
                    "filename": {"type": "STRING"},
                    "page_number": {"type": "INTEGER"},
                },
                "required": ["page_id", "page_number"],
            },
        },
    },
    "required": ["sufficient_evidence", "answer", "citations"],
}


class UnconfiguredVisionAnswerProvider:
    """Placeholder adapter used when no vision answer provider or API key is configured."""

    def __init__(
        self,
        *,
        provider_name: str = "none",
        model_name: str | None = None,
        reason: str | None = None,
    ) -> None:
        self._provider_name = provider_name
        self._model_name = model_name
        self._reason = reason

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str | None:
        return self._model_name

    @property
    def is_configured(self) -> bool:
        return False

    @property
    def is_mock(self) -> bool:
        return False

    @property
    def unconfigured_reason(self) -> str:
        return self._reason or (
            "Vision answer provider is not configured. Set VISURAG_ANSWER_PROVIDER "
            "(e.g. 'gemini') and VISURAG_ANSWER_API_KEY in your environment."
        )

    def generate_answer(
        self,
        *,
        query: str,
        evidence_pages: Sequence[AnswerEvidencePage],
    ) -> ProviderAnswerOutput:
        raise AnswerProviderError(self.unconfigured_reason)


class MockVisionAnswerProvider:
    """Deterministic mock vision answer provider for offline tests (never real visual QA)."""

    def __init__(self, model_name: str = "mock-vision-answer-v1") -> None:
        self._model_name = model_name

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str | None:
        return self._model_name

    @property
    def is_configured(self) -> bool:
        return True

    @property
    def is_mock(self) -> bool:
        return True

    def generate_answer(
        self,
        *,
        query: str,
        evidence_pages: Sequence[AnswerEvidencePage],
    ) -> ProviderAnswerOutput:
        if not evidence_pages or "unanswerable" in query.lower():
            return ProviderAnswerOutput(
                sufficient_evidence=False,
                answer=None,
                citations=[],
                reason="Mock provider abstained due to insufficient evidence.",
            )
        top = evidence_pages[0]
        return ProviderAnswerOutput(
            sufficient_evidence=True,
            answer=(
                f"[Mock answer] Reviewed {len(evidence_pages)} retrieved page(s); "
                f"primary evidence is {top.filename} page {top.page_number}."
            ),
            citations=[
                RawCitation(
                    page_id=str(top.page_id),
                    document_id=str(top.document_id),
                    filename=top.filename,
                    page_number=top.page_number,
                )
            ],
            reason=None,
        )


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


class GeminiVisionAnswerProvider:
    """Gemini multimodal REST adapter using httpx with strict structured JSON output.

    Sends the API key exclusively via the `x-goog-api-key` HTTP header (never in URLs or logs).
    """

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    DEFAULT_MODEL = "gemini-3.5-flash-lite"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str | None = None,
        timeout_seconds: float = 30.0,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Gemini API key must not be empty.")
        self._api_key = api_key.strip()
        self._model_name = (model_name or self.DEFAULT_MODEL).strip()
        self._timeout_seconds = timeout_seconds
        self._base_url = base_url.rstrip("/")
        self._client = client

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str | None:
        return self._model_name

    @property
    def is_configured(self) -> bool:
        return True

    @property
    def is_mock(self) -> bool:
        return False

    def _build_request_body(
        self,
        query: str,
        evidence_pages: Sequence[AnswerEvidencePage],
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [
            {
                "text": (
                    f"Question: {query}\n\n"
                    f"Below are {len(evidence_pages)} retrieved PDF page image(s). "
                    "Use ONLY these images to answer. Cite only pages that directly support "
                    "your answer."
                )
            }
        ]
        for idx, page in enumerate(evidence_pages, start=1):
            parts.append(
                {
                    "text": (
                        f"Evidence Page #{idx}: "
                        f"page_id={page.page_id} | document_id={page.document_id} | "
                        f"filename={page.filename} | page_number={page.page_number}"
                    )
                }
            )
            parts.append(
                {
                    "inline_data": {
                        "mime_type": page.mime_type,
                        "data": base64.b64encode(page.image_bytes).decode("ascii"),
                    }
                }
            )

        return {
            "system_instruction": {"parts": [{"text": GROUNDED_SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_RESPONSE_SCHEMA,
            },
        }

    def _parse_response(self, payload: dict[str, Any]) -> ProviderAnswerOutput:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise AnswerProviderError("Vision model returned no candidates.")

        content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts:
            raise AnswerProviderError("Vision model returned an empty response.")

        text_chunks = [
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        ]
        raw_text = _strip_json_fences("".join(text_chunks))
        if not raw_text:
            raise AnswerProviderError("Vision model returned no JSON text.")

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise AnswerProviderError("Vision model returned invalid JSON output.") from exc

        if not isinstance(parsed, dict):
            raise AnswerProviderError("Vision model JSON output must be an object.")

        sufficient = bool(parsed.get("sufficient_evidence", False))
        answer_raw = parsed.get("answer")
        answer = answer_raw.strip() if isinstance(answer_raw, str) and answer_raw.strip() else None
        reason_raw = parsed.get("reason")
        reason = reason_raw.strip() if isinstance(reason_raw, str) and reason_raw.strip() else None

        citations: list[RawCitation] = []
        raw_citations = parsed.get("citations")
        if isinstance(raw_citations, list):
            for item in raw_citations:
                if not isinstance(item, dict):
                    continue
                page_id = item.get("page_id")
                if not isinstance(page_id, str) or not page_id.strip():
                    continue
                doc_id = item.get("document_id")
                fname = item.get("filename")
                page_num = item.get("page_number")
                citations.append(
                    RawCitation(
                        page_id=page_id.strip(),
                        document_id=doc_id.strip() if isinstance(doc_id, str) else None,
                        filename=fname.strip() if isinstance(fname, str) else None,
                        page_number=int(page_num)
                        if isinstance(page_num, int) and not isinstance(page_num, bool)
                        else None,
                    )
                )

        return ProviderAnswerOutput(
            sufficient_evidence=sufficient,
            answer=answer,
            citations=citations,
            reason=reason,
        )

    def generate_answer(
        self,
        *,
        query: str,
        evidence_pages: Sequence[AnswerEvidencePage],
    ) -> ProviderAnswerOutput:
        if not evidence_pages:
            return ProviderAnswerOutput(
                sufficient_evidence=False,
                answer=None,
                citations=[],
                reason="No evidence pages provided.",
            )

        url = f"{self._base_url}/models/{self._model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        body = self._build_request_body(query, evidence_pages)

        try:
            if self._client is not None:
                response = self._client.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=self._timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    response = client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise AnswerProviderError("Vision answer provider request timed out.") from exc
        except httpx.HTTPError as exc:
            raise AnswerProviderError("Unable to reach vision answer provider.") from exc

        if response.status_code == 401 or response.status_code == 403:
            raise AnswerProviderError("Vision answer provider rejected authentication credentials.")
        if response.status_code == 429:
            raise AnswerProviderError("Vision answer provider rate limit exceeded.")
        if response.status_code >= 400:
            raise AnswerProviderError(
                f"Vision answer provider returned HTTP {response.status_code}."
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise AnswerProviderError(
                "Vision answer provider returned non-JSON HTTP body."
            ) from exc

        return self._parse_response(payload)
