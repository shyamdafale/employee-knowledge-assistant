"""Embedding model factory. Both options run locally and are free."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from src.config import Settings
from src.logger import get_logger

logger = get_logger("embeddings")


class OllamaEmbeddingAdapter(Embeddings):
    """LangChain Embeddings adapter backed directly by the Ollama Python client."""

    def __init__(self, model: str, base_url: str) -> None:
        import ollama

        host = base_url.rstrip("/")
        self.model = model
        self._client = ollama.Client(host=host)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._client.embed(model=self.model, input=texts)
        return [list(vector) for vector in result.embeddings]

    def embed_query(self, text: str) -> list[float]:
        result = self._client.embed(model=self.model, input=text)
        return list(result.embeddings[0])


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "ollama":
        logger.info("Using Ollama embeddings: %s", settings.ollama_embedding_model)
        return OllamaEmbeddingAdapter(settings.ollama_embedding_model, settings.ollama_base_url)

    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Using sentence-transformers embeddings: %s", settings.embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
