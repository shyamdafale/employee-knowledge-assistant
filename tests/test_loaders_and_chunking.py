from pathlib import Path

import pytest

from src.chunking import split_documents
from src.loaders import load_documents
from tests.conftest import SAMPLE_DOCS


def test_loads_all_sample_formats():
    result = load_documents(SAMPLE_DOCS)
    types = {d.metadata["file_type"] for d in result.documents}
    assert {"pdf", "docx", "txt", "md"} <= types
    assert not result.errors


def test_pdf_pages_are_numbered():
    result = load_documents(SAMPLE_DOCS)
    pages = {d.metadata["page"] for d in result.documents if d.metadata["source"] == "Leave_Policy.pdf"}
    assert pages == {1, 2}


def test_docx_tables_are_extracted():
    result = load_documents(SAMPLE_DOCS)
    benefits = next(d for d in result.documents if d.metadata["source"] == "Benefits_Guide.docx")
    assert "Group health insurance" in benefits.page_content


def test_bad_and_unsupported_files_do_not_stop_the_batch(tmp_path: Path):
    (tmp_path / "good.txt").write_text("Annual leave is 24 days.", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")
    result = load_documents(tmp_path)
    assert result.loaded_files == ["good.txt"]
    assert {e.file for e in result.errors} == {"broken.pdf", "empty.md"}
    assert result.skipped == ["image.png"]


def test_missing_folder_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_chunks_have_unique_ids_and_respect_size():
    result = load_documents(SAMPLE_DOCS)
    chunks = split_documents(result.documents, chunk_size=300, chunk_overlap=50)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(len(c.page_content) <= 300 for c in chunks)
