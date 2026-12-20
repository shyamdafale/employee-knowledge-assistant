"""Hybrid retrieval: vector (semantic) search + BM25 (keyword) search, merged with
Reciprocal Rank Fusion (RRF).

Why hybrid?
  * Vector search finds paraphrases ("time off" ~ "annual leave").
  * BM25 finds exact terms the embedding model may blur (policy codes, "MFA", "VPN", numbers).
Why RRF?
  * The two retrievers produce scores on incompatible scales (cosine distance vs BM25).
    RRF uses only ranks: score(d) = sum over retrievers of 1 / (k + rank(d)).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from rank_bm25 import BM25Okapi

from src.logger import get_logger

logger = get_logger("retrieval")

_STOPWORDS = frozenset(
    """a an and are as at be by can do does for from how i if in is it its me my of on or our
    should so that the their there this to was we what when where which who why will with you your""".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stop-words (used by BM25)."""
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in _STOPWORDS]


@dataclass
class RetrievedChunk:
    document: Document
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    citation_id: int | None = None  # set when the chunk is shown to the LLM as [n]

    @property
    def chunk_id(self) -> str:
        return self.document.metadata["chunk_id"]

    @property
    def source(self) -> str:
        return self.document.metadata.get("source", "unknown")

    @property
    def page(self) -> int | None:
        return self.document.metadata.get("page")

    @property
    def location(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source

    @property
    def retrieved_by(self) -> str:
        methods = [name for name, rank in (("vector", self.vector_rank), ("bm25", self.bm25_rank)) if rank]
        return " + ".join(methods)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[Document]], k: int = 60
) -> list[RetrievedChunk]:
    """Merge several ranked lists of documents into one, best first.

    `ranked_lists` maps a retriever name ("vector" / "bm25") to its results in rank order.
    """
    fused: dict[str, RetrievedChunk] = {}
    for retriever_name, docs in ranked_lists.items():
        for rank, doc in enumerate(docs, start=1):
            chunk_id = doc.metadata["chunk_id"]
            item = fused.setdefault(chunk_id, RetrievedChunk(document=doc))
            item.rrf_score += 1.0 / (k + rank)
            setattr(item, f"{retriever_name}_rank", rank)
    return sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)


@dataclass
class HybridRetriever:
    vectorstore: VectorStore
    chunks: list[Document]
    vector_k: int = 10
    bm25_k: int = 10
    rrf_k: int = 60
    _bm25: BM25Okapi | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.chunks:
            raise ValueError("HybridRetriever needs at least one chunk for BM25")
        self._bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks])
        logger.info("BM25 index built over %d chunks", len(self.chunks))

    def vector_search(self, query: str) -> list[Document]:
        return self.vectorstore.similarity_search(query, k=self.vector_k)

    def keyword_search(self, query: str) -> list[Document]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # Drop chunks that share no query term at all (score 0).
        return [self.chunks[i] for i in ranked[: self.bm25_k] if scores[i] > 0]

    def search(self, query: str) -> list[RetrievedChunk]:
        vector_docs = self.vector_search(query)
        bm25_docs = self.keyword_search(query)
        fused = reciprocal_rank_fusion({"vector": vector_docs, "bm25": bm25_docs}, k=self.rrf_k)
        logger.info(
            "Hybrid search: %d vector + %d bm25 -> %d unique candidates",
            len(vector_docs),
            len(bm25_docs),
            len(fused),
        )
        return fused
