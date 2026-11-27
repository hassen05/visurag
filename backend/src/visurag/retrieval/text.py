"""Pure-Python BM25 lexical page ranking and Reciprocal Rank Fusion (zero vendor deps)."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from uuid import UUID

from visurag.domain.models import Document, Page, RetrievalMethod, SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for baseline lexical page retrieval."""
    return _TOKEN_RE.findall(text.lower())


def _extract_snippet(text: str, query_tokens: set[str], max_chars: int = 160) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(tok in stripped.lower() for tok in query_tokens):
            return stripped[:max_chars]
    collapsed = " ".join(text.split())
    return collapsed[:max_chars] if collapsed else None


def rank_pages_bm25(
    query: str,
    pages: Sequence[tuple[Document, Page]],
    *,
    limit: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[SearchResult]:
    """Rank pages using BM25 over extracted `page.text_content` (and filename tokens)."""
    query_tokens = tokenize(query)
    if not query_tokens or not pages:
        return []

    tokenized_docs: list[tuple[Document, Page, list[str], Counter[str]]] = []
    doc_freq: Counter[str] = Counter()
    for doc, page in pages:
        combined = f"{doc.filename} {page.text_content or ''}"
        tokens = tokenize(combined)
        tf = Counter(tokens)
        tokenized_docs.append((doc, page, tokens, tf))
        for unique_term in tf:
            doc_freq[unique_term] += 1

    total_docs = len(tokenized_docs)
    avg_len = sum(len(tokens) for _, _, tokens, _ in tokenized_docs) / max(1, total_docs)
    unique_query_terms = list(dict.fromkeys(query_tokens))
    query_term_set = set(unique_query_terms)

    scored: list[SearchResult] = []
    for doc, page, tokens, tf in tokenized_docs:
        doc_len = len(tokens)
        if doc_len == 0:
            continue
        score = 0.0
        matched_any = False
        for term in unique_query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            matched_any = True
            df = doc_freq.get(term, 0)
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        if matched_any and score > 0.0:
            snippet = (
                _extract_snippet(page.text_content, query_term_set) if page.text_content else None
            )
            scored.append(
                SearchResult(
                    document_id=doc.id,
                    filename=doc.filename,
                    page_id=page.id,
                    page_number=page.page_number,
                    score=round(score, 6),
                    retrieval_method=RetrievalMethod.TEXT,
                    matched_text=snippet,
                )
            )

    scored.sort(key=lambda r: (-r.score, str(r.document_id), r.page_number, str(r.page_id)))
    return scored[:limit]


def reciprocal_rank_fusion(
    visual_results: Sequence[SearchResult],
    text_results: Sequence[SearchResult],
    *,
    retrieval_method: RetrievalMethod,
    limit: int = 5,
    rrf_k: int = 60,
) -> list[SearchResult]:
    """Fuse visual and text page rankings deterministically via Reciprocal Rank Fusion."""
    fused_scores: dict[UUID, float] = {}
    best_item: dict[UUID, SearchResult] = {}
    matched_texts: dict[UUID, str | None] = {}

    for rank, item in enumerate(visual_results, start=1):
        fused_scores[item.page_id] = fused_scores.get(item.page_id, 0.0) + (1.0 / (rrf_k + rank))
        best_item.setdefault(item.page_id, item)

    for rank, item in enumerate(text_results, start=1):
        fused_scores[item.page_id] = fused_scores.get(item.page_id, 0.0) + (1.0 / (rrf_k + rank))
        best_item.setdefault(item.page_id, item)
        if item.matched_text:
            matched_texts[item.page_id] = item.matched_text

    merged = [
        replace(
            best_item[page_id],
            score=round(score, 6),
            retrieval_method=retrieval_method,
            matched_text=matched_texts.get(page_id, best_item[page_id].matched_text),
        )
        for page_id, score in fused_scores.items()
    ]
    merged.sort(key=lambda r: (-r.score, str(r.document_id), r.page_number, str(r.page_id)))
    return merged[:limit]
