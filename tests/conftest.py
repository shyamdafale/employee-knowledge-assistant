"""Shared test fixtures. Tests run fully offline: fake embeddings, fake LLM, fake reranker."""

from __future__ import annotations

import sys
import types

_module_name = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
try:
    __import__(_module_name)
except ImportError:
    _shim = types.ModuleType(_module_name)

    class OTLPSpanExporter:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    _shim.OTLPSpanExporter = OTLPSpanExporter
    sys.modules[_module_name] = _shim

from pathlib import Path
from typing import Iterator

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.llm import ChatLLM, LLMUnavailableError
from src.retrieval import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = PROJECT_ROOT / "data" / "documents"


class FakeLLM(ChatLLM):
    """Returns scripted replies and records every call."""

    def __init__(self, replies: list[str] | None = None, name: str = "fake", fail: Exception | None = None):
        self.replies = list(replies or ["ok"])
        self.name = name
        self.fail = fail
        self.calls: list[tuple[str, list[dict]]] = []

    def stream(self, system, messages, *, effort=None) -> Iterator[str]:
        self.calls.append((system, messages))
        if self.fail:
            raise self.fail
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        for word in reply.split(" "):
            yield word + " "


class KeywordReranker:
    """Scores 1.0 if any query word (len>3) appears in the chunk, else 0.0."""

    model_name = "keyword-fake"

    def rerank(self, query, chunks, top_n):
        words = [w for w in query.lower().split() if len(w) > 3]
        for c in chunks:
            c.rerank_score = 1.0 if any(w.strip("?.,") in c.document.page_content.lower() for w in words) else 0.0
        return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)[:top_n]


@pytest.fixture
def sample_chunks() -> list[Document]:
    texts = {
        "Leave_Policy.pdf#p1#c0": "Full-time employees receive 24 working days of paid annual leave.",
        "Leave_Policy.pdf#p1#c1": "Up to 10 days of unused annual leave may be carried forward.",
        "IT_Security_Policy.md#c0": "To reset your VPN password use the self-service portal with MFA.",
        "Travel_Policy.pdf#p1#c0": "Hotel limit in Tier 1 cities such as Mumbai is INR 9,000 per night.",
    }
    return [
        Document(page_content=t, metadata={"chunk_id": cid, "source": cid.split("#")[0], "page": 1 if ".pdf" in cid else None})
        for cid, t in texts.items()
    ]


@pytest.fixture
def retriever(tmp_path, sample_chunks) -> HybridRetriever:
    store = Chroma(
        collection_name="test",
        embedding_function=DeterministicFakeEmbedding(size=64),
        persist_directory=str(tmp_path / "db"),
    )
    store.add_documents(sample_chunks, ids=[c.metadata["chunk_id"] for c in sample_chunks])
    return HybridRetriever(vectorstore=store, chunks=sample_chunks, vector_k=4, bm25_k=4)


__all__ = ["FakeLLM", "KeywordReranker", "LLMUnavailableError", "SAMPLE_DOCS"]
