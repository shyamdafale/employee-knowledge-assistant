import pytest

from src.llm import FallbackLLM, LLMError, LLMUnavailableError
from src.memory import ConversationMemory
from src.prompts import NOT_FOUND_MESSAGE
from src.rag_pipeline import RAGPipeline, cited_chunks
from tests.conftest import FakeLLM, KeywordReranker


def make_pipeline(retriever, llm):
    return RAGPipeline(retriever, KeywordReranker(), llm, rerank_top_n=2, rerank_min_score=0.5)


def test_answer_is_grounded_and_cites_sources(retriever):
    llm = FakeLLM(["You get 24 days of annual leave [1]."])
    result = make_pipeline(retriever, llm).ask("How many days of annual leave?")
    assert result.found
    assert result.sources[0].source == "Leave_Policy.pdf"
    system, messages = llm.calls[-1]
    assert "ONLY the numbered" in system
    assert "[1] Source: Leave_Policy.pdf, page 1" in messages[-1]["content"]


def test_irrelevant_question_returns_not_found_without_llm_call(retriever):
    llm = FakeLLM()
    result = make_pipeline(retriever, llm).ask("Tell me about the quantum spaceship programme")
    assert result.answer == NOT_FOUND_MESSAGE
    assert not result.found and result.sources == []
    assert llm.calls == []  # gated before the LLM


def test_llm_saying_not_found_hides_sources(retriever):
    llm = FakeLLM([NOT_FOUND_MESSAGE])
    result = make_pipeline(retriever, llm).ask("What is the annual leave encashment tax rate?")
    assert not result.found and result.sources == []


def test_follow_up_is_condensed_using_memory(retriever):
    llm = FakeLLM(["What is the carry-forward rule for annual leave?", "Up to 10 days can be carried forward [1]."])
    memory = ConversationMemory(max_turns=3)
    memory.add_turn("What is the leave policy?", "Employees receive 24 days of annual leave.")
    result = make_pipeline(retriever, llm).ask("What about carry-forward?", memory.recent_messages())
    assert result.standalone_question == "What is the carry-forward rule for annual leave?"
    assert result.sources[0].chunk_id == "Leave_Policy.pdf#p1#c1"
    # The answer call receives the previous turn as history.
    _, answer_messages = llm.calls[-1]
    assert answer_messages[0]["content"] == "What is the leave policy?"


def test_no_condense_call_without_history(retriever):
    llm = FakeLLM(["24 days [1]."])
    make_pipeline(retriever, llm).ask("annual leave days?")
    assert len(llm.calls) == 1


def test_cited_chunks_falls_back_to_all_context(retriever):
    _, context = make_pipeline(retriever, FakeLLM()).retrieve("annual leave")
    assert cited_chunks("No citation here.", context) == context
    assert cited_chunks("See [2] and [1, 2].", context) == [context[1], context[0]]


# ----------------------------------------------------------------- fallback LLM
def test_fallback_used_when_primary_unavailable():
    primary = FakeLLM(name="claude", fail=LLMUnavailableError("offline"))
    backup = FakeLLM(["local answer"], name="ollama")
    llm = FallbackLLM([primary, backup])
    assert llm.complete("sys", [{"role": "user", "content": "hi"}]) == "local answer"
    assert llm.last_used == "ollama"
    assert [p.name for p in llm.active_providers()] == ["claude", "ollama"]  # transient: still active


def test_permanent_failure_disables_provider_for_session():
    primary = FakeLLM(name="claude", fail=LLMUnavailableError("bad key", permanent=True))
    llm = FallbackLLM([primary, FakeLLM(["x"], name="ollama")])
    llm.complete("sys", [{"role": "user", "content": "hi"}])
    assert [p.name for p in llm.active_providers()] == ["ollama"]


def test_all_providers_failing_raises():
    llm = FallbackLLM([FakeLLM(name="a", fail=LLMUnavailableError("x")), FakeLLM(name="b", fail=LLMUnavailableError("y"))])
    with pytest.raises(LLMError):
        llm.complete("sys", [{"role": "user", "content": "hi"}])


def test_memory_window():
    memory = ConversationMemory(max_turns=2)
    for i in range(5):
        memory.add_turn(f"q{i}", f"a{i}")
    msgs = memory.recent_messages()
    assert [m["content"] for m in msgs] == ["q3", "a3", "q4", "a4"]
    memory.clear()
    assert len(memory) == 0
