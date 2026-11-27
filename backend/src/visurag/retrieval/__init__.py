"""Vector retrieval adapters (Qdrant, in-memory MaxSim, BM25/RRF) and evaluation metrics."""

from visurag.retrieval.health import QdrantHealthProbe
from visurag.retrieval.interface import NoopVectorIndexDeleter, VectorIndexDeleter, VectorStore
from visurag.retrieval.memory import InMemoryVectorStore, max_sim_score
from visurag.retrieval.metrics import (
    AnswerCaseObservation,
    AnswerMetricsSummary,
    RetrievalEvalCase,
    RetrievalMetricsSummary,
    percentile,
    recall_at_k,
    reciprocal_rank_at_k,
    summarize_answer_metrics,
    summarize_retrieval_metrics,
)
from visurag.retrieval.qdrant import QdrantVectorStore
from visurag.retrieval.text import rank_pages_bm25, reciprocal_rank_fusion, tokenize

__all__ = [
    "AnswerCaseObservation",
    "AnswerMetricsSummary",
    "InMemoryVectorStore",
    "NoopVectorIndexDeleter",
    "QdrantHealthProbe",
    "QdrantVectorStore",
    "RetrievalEvalCase",
    "RetrievalMetricsSummary",
    "VectorIndexDeleter",
    "VectorStore",
    "max_sim_score",
    "percentile",
    "rank_pages_bm25",
    "recall_at_k",
    "reciprocal_rank_at_k",
    "reciprocal_rank_fusion",
    "summarize_answer_metrics",
    "summarize_retrieval_metrics",
    "tokenize",
]
