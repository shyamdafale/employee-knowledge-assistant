"""ChromaDB vector store: build (ingestion) and load (query time)."""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path


def _install_chroma_import_compatibility() -> None:
    """Avoid loading the unused OTLP/gRPC exporter on systems that block it.

    ChromaDB eagerly imports the OpenTelemetry gRPC exporter, even though local
    telemetry is disabled by default. On Windows, Application Control can block
    grpcio's native cygrpc.pyd DLL. A small module shim keeps Chroma local
    operation working while preserving normal behavior when grpc works.
    """
    try:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter  # noqa: F401
        return
    except ImportError:
        module_name = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
        if module_name not in sys.modules:
            shim = types.ModuleType(module_name)

            class OTLPSpanExporter:  # type: ignore[no-redef]
                def __init__(self, *args: object, **kwargs: object) -> None:
                    pass

                def export(self, *args: object, **kwargs: object) -> object:
                    return None

                def shutdown(self) -> None:
                    pass

                def force_flush(self, timeout_millis: int = 30000) -> bool:
                    return True

            shim.OTLPSpanExporter = OTLPSpanExporter  # type: ignore[attr-defined]
            sys.modules[module_name] = shim


_install_chroma_import_compatibility()

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.logger import get_logger

logger = get_logger("vectorstore")

MANIFEST_NAME = "index_manifest.json"
_BATCH_SIZE = 256


class IndexNotFoundError(RuntimeError):
    """Raised when the app starts before documents have been ingested."""


def build_vectorstore(
    chunks: list[Document],
    embeddings: Embeddings,
    persist_dir: Path,
    collection_name: str,
    manifest_extra: dict | None = None,
) -> Chroma:
    """(Re)build the index from scratch so deleted/changed documents never linger."""
    if not chunks:
        raise ValueError("No chunks to index")

    persist_dir.mkdir(parents=True, exist_ok=True)
    (persist_dir / MANIFEST_NAME).unlink(missing_ok=True)

    def open_store() -> Chroma:
        return Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )

    # Drop the old collection through Chroma's API rather than deleting files:
    # on Windows the database files stay locked while the app has them open.
    open_store().delete_collection()
    store = open_store()
    for start in range(0, len(chunks), _BATCH_SIZE):
        batch = chunks[start : start + _BATCH_SIZE]
        store.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
        logger.info("Indexed %d/%d chunks", min(start + _BATCH_SIZE, len(chunks)), len(chunks))

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunk_count": len(chunks),
        "sources": sorted({c.metadata["source"] for c in chunks}),
        **(manifest_extra or {}),
    }
    (persist_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return store


def load_vectorstore(embeddings: Embeddings, persist_dir: Path, collection_name: str) -> Chroma:
    if not (persist_dir / MANIFEST_NAME).exists():
        raise IndexNotFoundError(
            f"No index found in {persist_dir}. Run `python ingest.py` (or use 'Rebuild index' in the app) first."
        )
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    if not store.get(limit=1)["ids"]:
        raise IndexNotFoundError("The index is empty. Add documents and run `python ingest.py`.")
    return store


def get_all_chunks(store: Chroma) -> list[Document]:
    """Read every stored chunk back (needed to build the in-memory BM25 index)."""
    data = store.get(include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
    ]


def read_manifest(persist_dir: Path) -> dict:
    path = persist_dir / MANIFEST_NAME
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
