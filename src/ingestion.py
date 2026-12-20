"""Ingestion pipeline: load -> chunk -> embed -> store."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.chunking import split_documents
from src.config import Settings
from src.embeddings import get_embeddings
from src.loaders import LoadError, load_documents
from src.logger import get_logger
from src.vectorstore import build_vectorstore

logger = get_logger("ingestion")


@dataclass
class IngestionReport:
    files_loaded: list[str]
    chunk_count: int
    seconds: float
    errors: list[LoadError] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def run_ingestion(settings: Settings, embeddings=None) -> IngestionReport:
    started = time.perf_counter()
    logger.info("Loading documents from %s", settings.docs_dir)
    result = load_documents(settings.docs_dir)
    if not result.documents:
        raise ValueError(
            f"No readable documents found in {settings.docs_dir}. "
            "Add .pdf, .docx, .txt or .md files and try again."
        )

    chunks = split_documents(result.documents, settings.chunk_size, settings.chunk_overlap)
    logger.info("Split %d section(s) into %d chunks", len(result.documents), len(chunks))

    embeddings = embeddings or get_embeddings(settings)
    build_vectorstore(
        chunks,
        embeddings,
        settings.vector_db_dir,
        settings.collection_name,
        manifest_extra={
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model
            if settings.embedding_provider == "huggingface"
            else settings.ollama_embedding_model,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
    )
    report = IngestionReport(
        files_loaded=result.loaded_files,
        chunk_count=len(chunks),
        seconds=time.perf_counter() - started,
        errors=result.errors,
        skipped=result.skipped,
    )
    logger.info("Ingestion finished: %d files, %d chunks in %.1fs", len(report.files_loaded), report.chunk_count, report.seconds)
    return report
