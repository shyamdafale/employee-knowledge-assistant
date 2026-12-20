"""Split documents into overlapping chunks with stable IDs."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split on paragraph -> line -> sentence -> word boundaries, in that order of preference.

    Every chunk gets a deterministic `chunk_id` ("<file>#p<page>#c<n>") used as
    the vector-store ID and to merge vector and BM25 results during hybrid search.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for doc in documents:
        for index, piece in enumerate(splitter.split_documents([doc])):
            page = doc.metadata.get("page")
            page_part = f"#p{page}" if page is not None else ""
            piece.metadata["chunk_id"] = f"{doc.metadata['source']}{page_part}#c{index}"
            chunks.append(piece)
    return chunks
