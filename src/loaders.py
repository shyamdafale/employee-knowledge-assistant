"""Document loaders for PDF, DOCX, TXT and Markdown files.

Each loader returns LangChain `Document` objects with metadata:
    source     file name (used for citations)
    page       1-based page number (PDF only)
    file_type  extension without the dot
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from docx import Document as DocxDocument
from docx.table import Table
from langchain_core.documents import Document
from pypdf import PdfReader

from src.logger import get_logger

logger = get_logger("loaders")


@dataclass
class LoadError:
    file: str
    reason: str


@dataclass
class LoadResult:
    documents: list[Document]
    errors: list[LoadError]
    skipped: list[str]

    @property
    def loaded_files(self) -> list[str]:
        return sorted({doc.metadata["source"] for doc in self.documents})


def _clean(text: str) -> str:
    """Normalise whitespace while keeping paragraph breaks."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned: list[str] = []
    for line in lines:
        if line or (cleaned and cleaned[-1]):
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("PDF is password protected")
    docs = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            docs.append(
                Document(page_content=text, metadata={"source": path.name, "page": page_number, "file_type": "pdf"})
            )
    return docs


def load_docx(path: Path) -> list[Document]:
    doc = DocxDocument(str(path))
    parts: list[str] = []
    # Walk paragraphs and tables in document order (policies often keep entitlements in tables).
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        elif block.text.strip():
            parts.append(block.text)
    text = _clean("\n".join(parts))
    return [Document(page_content=text, metadata={"source": path.name, "file_type": "docx"})] if text else []


def load_text(path: Path) -> list[Document]:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="latin-1")
    text = _clean(raw)
    file_type = path.suffix.lower().lstrip(".")
    return [Document(page_content=text, metadata={"source": path.name, "file_type": file_type})] if text else []


LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
}

SUPPORTED_EXTENSIONS = tuple(sorted(LOADERS))


def load_documents(docs_dir: Path) -> LoadResult:
    """Load every supported file in `docs_dir` (recursively).

    A broken file never stops the whole batch: it is recorded in `errors`
    and the remaining files are still loaded.
    """
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")

    documents: list[Document] = []
    errors: list[LoadError] = []
    skipped: list[str] = []

    for path in sorted(p for p in docs_dir.rglob("*") if p.is_file()):
        if path.name.startswith((".", "~$")):
            continue  # hidden files and Office lock files
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            skipped.append(path.name)
            logger.info("Skipping unsupported file: %s", path.name)
            continue
        try:
            docs = loader(path)
        except Exception as exc:  # noqa: BLE001 - any parser error should not stop the batch
            logger.warning("Failed to load %s: %s", path.name, exc)
            errors.append(LoadError(file=path.name, reason=str(exc) or type(exc).__name__))
            continue
        if not docs:
            errors.append(LoadError(file=path.name, reason="No extractable text (scanned or empty file?)"))
            logger.warning("No text extracted from %s", path.name)
            continue
        documents.extend(docs)
        logger.info("Loaded %s (%d section(s))", path.name, len(docs))

    return LoadResult(documents=documents, errors=errors, skipped=skipped)
