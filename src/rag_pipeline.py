"""The RAG pipeline that ties everything together.

    question + history
        -> condense into a standalone question      (memory-aware, LLM call #1, only if there is history)
        -> hybrid search: vector + BM25, fused by RRF
        -> cross-encoder rerank, keep top-n
        -> relevance gate (nothing relevant -> "not found", no LLM call)
        -> grounded answer with [n] citations        (LLM call #2, streamed)
        -> sources = the excerpts the answer actually cited
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

from src.config import Settings
from src.llm import ChatLLM, LLMError
from src.logger import get_logger
from src.prompts import (
    ANSWER_SYSTEM_PROMPT,
    ANSWER_USER_TEMPLATE,
    CONDENSE_SYSTEM_PROMPT,
    NOT_FOUND_MESSAGE,
    format_context,
    format_history_for_condense,
)
from src.reranker import Reranker
from src.retrieval import HybridRetriever, RetrievedChunk

logger = get_logger("rag")

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_MAX_HISTORY_CHARS = 600  # per message, when condensing


@dataclass
class PreparedQuery:
    question: str
    standalone_question: str
    candidates: list[RetrievedChunk]
    context: list[RetrievedChunk]
    found: bool


@dataclass
class RAGAnswer:
    question: str
    standalone_question: str
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    context: list[RetrievedChunk] = field(default_factory=list)
    found: bool = True
    provider: str | None = None


def is_not_found(answer: str) -> bool:
    return NOT_FOUND_MESSAGE[:40].lower() in answer.lower()


def cited_chunks(answer: str, context: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Return the context chunks referenced as [n] in the answer, in citation order.
    If the model cited nothing, fall back to all context chunks so sources are never hidden."""
    by_id = {c.citation_id: c for c in context}
    cited: list[RetrievedChunk] = []
    for match in _CITATION_RE.finditer(answer):
        for number in match.group(1).split(","):
            chunk = by_id.get(int(number))
            if chunk is not None and chunk not in cited:
                cited.append(chunk)
    return cited or list(context)


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        llm: ChatLLM,
        rerank_top_n: int = 4,
        rerank_min_score: float = 0.05,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.rerank_top_n = rerank_top_n
        self.rerank_min_score = rerank_min_score

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_settings(cls, settings: Settings, llm: ChatLLM | None = None) -> "RAGPipeline":
        from src.embeddings import get_embeddings
        from src.llm import build_llm
        from src.reranker import build_reranker
        from src.vectorstore import get_all_chunks, load_vectorstore

        store = load_vectorstore(get_embeddings(settings), settings.vector_db_dir, settings.collection_name)
        retriever = HybridRetriever(
            vectorstore=store,
            chunks=get_all_chunks(store),
            vector_k=settings.vector_top_k,
            bm25_k=settings.bm25_top_k,
            rrf_k=settings.rrf_k,
        )
        return cls(
            retriever=retriever,
            reranker=build_reranker(
                settings.reranker_model,
                use_cross_encoder=settings.embedding_provider == "huggingface",
            ),
            llm=llm or build_llm(settings),
            rerank_top_n=settings.rerank_top_n,
            rerank_min_score=settings.rerank_min_score,
        )

    # ------------------------------------------------------------------ steps
    def condense_question(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up like "what about carry-forward?" into a standalone question."""
        if not history:
            return question
        trimmed = [
            {"role": m["role"], "content": m["content"][:_MAX_HISTORY_CHARS]} for m in history
        ]
        try:
            rewritten = self.llm.complete(
                CONDENSE_SYSTEM_PROMPT,
                [{"role": "user", "content": format_history_for_condense(trimmed, question)}],
                effort="low",
            )
        except LLMError as exc:
            logger.warning("Question condensing failed, using the original question: %s", exc)
            return question
        rewritten = rewritten.strip().strip('"').strip()
        if not rewritten or len(rewritten) > 500:
            return question
        logger.info("Condensed question: %r -> %r", question, rewritten)
        return rewritten

    def retrieve(self, query: str) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Return (all hybrid candidates, final reranked context)."""
        candidates = self.retriever.search(query)
        context = self.reranker.rerank(query, list(candidates), self.rerank_top_n)
        for number, chunk in enumerate(context, start=1):
            chunk.citation_id = number
        return candidates, context

    def _is_relevant(self, context: list[RetrievedChunk]) -> bool:
        if not context:
            return False
        best = context[0].rerank_score
        if best is None:  # no cross-encoder available: let the LLM decide
            return True
        return best >= self.rerank_min_score

    def prepare(self, question: str, history: list[dict] | None = None) -> PreparedQuery:
        history = history or []
        standalone = self.condense_question(question, history)
        candidates, context = self.retrieve(standalone)
        found = self._is_relevant(context)
        if not found:
            logger.info("No relevant context (best score below %.2f) -> not found", self.rerank_min_score)
        return PreparedQuery(
            question=question,
            standalone_question=standalone,
            candidates=candidates,
            context=context if found else [],
            found=found,
        )

    def generate(self, prepared: PreparedQuery, history: list[dict] | None = None) -> Iterator[str]:
        """Stream the grounded answer."""
        if not prepared.found:
            yield NOT_FOUND_MESSAGE
            return
        user_message = ANSWER_USER_TEMPLATE.format(
            context=format_context(prepared.context),
            # Original wording keeps the tone; the standalone form removes ambiguity.
            question=prepared.question
            if prepared.question == prepared.standalone_question
            else f"{prepared.question}\n(Interpreted as: {prepared.standalone_question})",
        )
        messages = list(history or []) + [{"role": "user", "content": user_message}]
        yield from self.llm.stream(ANSWER_SYSTEM_PROMPT, messages)

    def finalize(self, prepared: PreparedQuery, answer: str) -> RAGAnswer:
        found = prepared.found and not is_not_found(answer)
        return RAGAnswer(
            question=prepared.question,
            standalone_question=prepared.standalone_question,
            answer=answer.strip(),
            sources=cited_chunks(answer, prepared.context) if found else [],
            context=prepared.context,
            found=found,
            provider=getattr(self.llm, "last_used", None) if prepared.found else None,
        )

    def ask(self, question: str, history: list[dict] | None = None) -> RAGAnswer:
        """Non-streaming convenience wrapper (CLI, tests, batch evaluation)."""
        prepared = self.prepare(question, history)
        answer = "".join(self.generate(prepared, history))
        return self.finalize(prepared, answer)
