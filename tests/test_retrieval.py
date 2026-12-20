from langchain_core.documents import Document

from src.retrieval import reciprocal_rank_fusion, tokenize


def _doc(cid):
    return Document(page_content=cid, metadata={"chunk_id": cid})


def test_tokenize_removes_stopwords_and_punctuation():
    assert tokenize("How do I reset my VPN password?") == ["reset", "vpn", "password"]


def test_rrf_rewards_documents_found_by_both_retrievers():
    fused = reciprocal_rank_fusion(
        {"vector": [_doc("a"), _doc("b"), _doc("c")], "bm25": [_doc("c"), _doc("d")]}, k=60
    )
    ids = [c.chunk_id for c in fused]
    assert ids[0] == "c"  # in both lists -> highest fused score
    assert set(ids) == {"a", "b", "c", "d"}
    top = fused[0]
    assert top.vector_rank == 3 and top.bm25_rank == 1
    assert top.retrieved_by == "vector + bm25"


def test_keyword_search_finds_exact_terms(retriever):
    results = retriever.keyword_search("VPN password reset")
    assert results[0].metadata["chunk_id"] == "IT_Security_Policy.md#c0"


def test_keyword_search_ignores_unrelated_query(retriever):
    assert retriever.keyword_search("quantum spaceship") == []


def test_hybrid_search_returns_fused_candidates(retriever):
    results = retriever.search("carried forward annual leave")
    assert results[0].chunk_id == "Leave_Policy.pdf#p1#c1"
    assert all(r.rrf_score > 0 for r in results)
