"""Pure retrieval and answer-grounding evaluation metrics (kept strictly separate)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from visurag.domain.models import AnswerStatus


@dataclass(frozen=True)
class RetrievalEvalCase:
    """Single labeled retrieval evaluation item."""

    case_id: str
    question: str
    expected_pages: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class RetrievalMetricsSummary:
    """Aggregated retrieval metrics across an evaluation set."""

    total_cases: int
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float


@dataclass(frozen=True)
class AnswerCaseObservation:
    """Observed grounded-answer outcome for one evaluation question."""

    case_id: str
    answerable: bool
    status: AnswerStatus
    answer_text: str | None
    expected_fact_tokens: tuple[str, ...]
    expected_citations: tuple[tuple[str, int], ...]
    emitted_citations: tuple[tuple[str, int], ...]
    retrieved_pages: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class AnswerMetricsSummary:
    """Aggregated grounded-answer metrics (evaluated separately from retrieval)."""

    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    citation_validity_rate: float
    citation_precision: float
    answerable_fact_hit_rate: float
    abstention_accuracy: float


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute an inclusive linear-interpolated percentile (e.g. pct=50 or pct=95)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 3)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 3)


def recall_at_k(
    retrieved: Sequence[tuple[str, int]],
    expected: Sequence[tuple[str, int]],
    k: int,
) -> float:
    """Return 1.0 if at least one expected (document_key, page_number) appears in top-k."""
    if k < 1 or not expected:
        return 0.0
    expected_set = set(expected)
    top_k = retrieved[:k]
    return 1.0 if any(item in expected_set for item in top_k) else 0.0


def reciprocal_rank_at_k(
    retrieved: Sequence[tuple[str, int]],
    expected: Sequence[tuple[str, int]],
    k: int = 10,
) -> float:
    """Return 1/rank for the first expected match in top-k, else 0.0."""
    if k < 1 or not expected:
        return 0.0
    expected_set = set(expected)
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in expected_set:
            return 1.0 / rank
    return 0.0


def summarize_retrieval_metrics(
    results: Sequence[tuple[Sequence[tuple[str, int]], Sequence[tuple[str, int]]]],
) -> RetrievalMetricsSummary:
    """Compute mean Recall@1, Recall@5, Recall@10, and MRR@10 across evaluation cases."""
    total = len(results)
    if total == 0:
        return RetrievalMetricsSummary(
            total_cases=0,
            recall_at_1=0.0,
            recall_at_5=0.0,
            recall_at_10=0.0,
            mrr_at_10=0.0,
        )

    r1 = sum(recall_at_k(ret, exp, 1) for ret, exp in results) / total
    r5 = sum(recall_at_k(ret, exp, 5) for ret, exp in results) / total
    r10 = sum(recall_at_k(ret, exp, 10) for ret, exp in results) / total
    mrr10 = sum(reciprocal_rank_at_k(ret, exp, 10) for ret, exp in results) / total
    return RetrievalMetricsSummary(
        total_cases=total,
        recall_at_1=round(r1, 4),
        recall_at_5=round(r5, 4),
        recall_at_10=round(r10, 4),
        mrr_at_10=round(mrr10, 4),
    )


def summarize_answer_metrics(
    observations: Sequence[AnswerCaseObservation],
) -> AnswerMetricsSummary:
    """Compute citation validity, citation precision, fact-hit rate, and abstention accuracy."""
    total = len(observations)
    answerable = [o for o in observations if o.answerable]
    unanswerable = [o for o in observations if not o.answerable]

    total_emitted = 0
    valid_emitted = 0
    precise_emitted = 0
    fact_hits = 0
    correct_abstentions = 0

    for obs in observations:
        retrieved_set = set(obs.retrieved_pages)
        expected_cit_set = set(obs.expected_citations)
        for cit in obs.emitted_citations:
            total_emitted += 1
            if cit in retrieved_set:
                valid_emitted += 1
            if cit in expected_cit_set:
                precise_emitted += 1

        if obs.answerable:
            if obs.status == AnswerStatus.ANSWERED and obs.answer_text:
                lower_answer = obs.answer_text.lower()
                if obs.expected_fact_tokens and all(
                    tok.lower() in lower_answer for tok in obs.expected_fact_tokens
                ):
                    fact_hits += 1
        else:
            if (
                obs.status == AnswerStatus.INSUFFICIENT_EVIDENCE
                and obs.answer_text is None
                and not obs.emitted_citations
            ):
                correct_abstentions += 1

    return AnswerMetricsSummary(
        total_cases=total,
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        citation_validity_rate=round(valid_emitted / total_emitted, 4) if total_emitted else 1.0,
        citation_precision=round(precise_emitted / total_emitted, 4) if total_emitted else 0.0,
        answerable_fact_hit_rate=(round(fact_hits / len(answerable), 4) if answerable else 0.0),
        abstention_accuracy=(
            round(correct_abstentions / len(unanswerable), 4) if unanswerable else 1.0
        ),
    )
