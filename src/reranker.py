"""Cross-encoder reranking.

The first-stage retrievers embed the query and each chunk *separately*, which is fast
but approximate. A cross-encoder reads the (query, chunk) pair *together* and scores
how well the chunk answers the query - slower, but much more precise. We therefore
run it only on the ~10-20 hybrid-search candidates.
"""

from __future__ import annotations

import math
from typing import Protocol

from src.logger import get_logger
from src.retrieval import RetrievedChunk

logger = get_logger("reranker")


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]: ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        logger.info("Loading cross-encoder reranker: %s", model_name)
        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        pairs = [(query, c.document.page_content) for c in chunks]
        raw_scores = [float(s) for s in self._model.predict(pairs)]
        # Normalise to 0..1 whatever activation this model/library version applies.
        if any(s < 0 or s > 1 for s in raw_scores):
            raw_scores = [_sigmoid(s) for s in raw_scores]
        for chunk, score in zip(chunks, raw_scores):
            chunk.rerank_score = score
        ranked = sorted(chunks, key=lambda c: c.rerank_score, reverse=True)
        logger.info(
            "Reranked %d candidates; top scores: %s",
            len(chunks),
            ", ".join(f"{c.rerank_score:.3f}" for c in ranked[:top_n]),
        )
        return ranked[:top_n]


class PassthroughReranker:
    """Used when the cross-encoder cannot be loaded: keeps the RRF order."""

    model_name = "none (RRF order)"

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        return chunks[:top_n]


def build_reranker(model_name: str, use_cross_encoder: bool = True) -> Reranker:
    if not use_cross_encoder:
        logger.info("Cross-encoder disabled for Ollama-only mode; using RRF order")
        return PassthroughReranker()
    try:
        return CrossEncoderReranker(model_name)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully, the app still works
        logger.warning("Could not load reranker %s (%s). Falling back to RRF order.", model_name, exc)
        return PassthroughReranker()
