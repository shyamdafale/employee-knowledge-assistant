"""Streamlit chat UI for the Employee Knowledge Assistant.

Run:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.ingestion import run_ingestion
from src.llm import LLMError
from src.logger import get_logger, setup_logging
from src.memory import ConversationMemory
from src.rag_pipeline import RAGAnswer, RAGPipeline
from src.retrieval import RetrievedChunk
from src.vectorstore import IndexNotFoundError, read_manifest

settings = get_settings()
setup_logging(settings.log_level, settings.log_file)
logger = get_logger("app")

st.set_page_config(page_title="Employee Knowledge Assistant", page_icon="📚", layout="wide")

EXAMPLE_QUESTIONS = [
    "How many days of annual leave do I get?",
    "How do I reset my VPN password?",
    "What is the daily meal allowance for domestic travel?",
    "Can I accept a gift from a vendor?",
]


# ----------------------------------------------------------------------------- state
@st.cache_resource(show_spinner="Loading models and index…")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline.from_settings(settings)


def init_state() -> None:
    st.session_state.setdefault("messages", [])  # rendered chat: dicts with role/content/sources/...
    st.session_state.setdefault("memory", ConversationMemory(settings.memory_turns))
    st.session_state.setdefault("pending_question", None)


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.memory.clear()


# ----------------------------------------------------------------------------- rendering
def render_sources(sources: list[RetrievedChunk]) -> None:
    if not sources:
        return
    unique = list(dict.fromkeys(chunk.location for chunk in sources))
    st.markdown("**Sources:** " + " · ".join(f"`{loc}`" for loc in unique))
    with st.expander("View source excerpts"):
        for chunk in sources:
            score = f" · relevance {chunk.rerank_score:.2f}" if chunk.rerank_score is not None else ""
            st.markdown(f"**[{chunk.citation_id}] {chunk.location}**{score}")
            st.caption(chunk.document.page_content)


def render_debug(entry: dict) -> None:
    debug = entry.get("debug")
    if not debug:
        return
    with st.expander("🔍 Retrieval details"):
        if debug["standalone_question"] != debug["question"]:
            st.markdown(f"**Rewritten question (memory):** {debug['standalone_question']}")
        st.markdown(f"**Hybrid candidates:** {len(debug['candidates'])} (vector + BM25, fused with RRF)")
        rows = [
            {
                "chunk": c.chunk_id,
                "found by": c.retrieved_by,
                "vector rank": c.vector_rank,
                "bm25 rank": c.bm25_rank,
                "rrf score": round(c.rrf_score, 4),
                "rerank score": None if c.rerank_score is None else round(c.rerank_score, 3),
                "in context": c in debug["context"],
            }
            for c in debug["candidates"]
        ]
        st.dataframe(rows, hide_index=True, width="stretch")


def render_message(entry: dict, show_debug: bool) -> None:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] == "assistant":
            render_sources(entry.get("sources", []))
            if entry.get("provider"):
                st.caption(f"Answered by {entry['provider']}")
            if show_debug:
                render_debug(entry)


# ----------------------------------------------------------------------------- sidebar
def sidebar(pipeline: RAGPipeline | None) -> bool:
    with st.sidebar:
        st.header("⚙️ Assistant")
        if pipeline is not None:
            llm = pipeline.llm
            providers = getattr(llm, "active_providers", lambda: [llm])()
            st.markdown("**LLM (in order):**")
            for p in providers:
                st.markdown(f"- {p.name}")
            st.markdown(f"**Reranker:** `{getattr(pipeline.reranker, 'model_name', 'custom')}`")

        manifest = read_manifest(settings.vector_db_dir)
        if manifest:
            st.markdown(f"**Indexed documents** ({manifest.get('chunk_count', '?')} chunks):")
            for name in manifest.get("sources", []):
                st.markdown(f"- {name}")
            st.caption(f"Index built {manifest.get('built_at', '')}")

        st.divider()
        show_debug = st.toggle("Show retrieval details", value=False)
        if st.button("🗑️ Clear conversation", width="stretch"):
            reset_conversation()
            st.rerun()
        if st.button("🔄 Rebuild index", width="stretch"):
            rebuild_index()
        st.caption(f"Memory: last {settings.memory_turns} exchanges")
    return show_debug


def rebuild_index() -> None:
    load_pipeline.clear()  # release the old index before rebuilding it
    with st.spinner("Indexing documents…"):
        try:
            report = run_ingestion(settings)
        except Exception as exc:  # noqa: BLE001 - show any ingestion problem in the UI
            logger.exception("Ingestion failed")
            st.sidebar.error(f"Indexing failed: {exc}")
            return
    msg = f"Indexed {len(report.files_loaded)} files into {report.chunk_count} chunks."
    if report.errors:
        msg += " Problems: " + "; ".join(f"{e.file} ({e.reason})" for e in report.errors)
    st.sidebar.success(msg)
    st.rerun()


# ----------------------------------------------------------------------------- main
def answer_question(pipeline: RAGPipeline, question: str, show_debug: bool) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    render_message(st.session_state.messages[-1], show_debug)

    history = st.session_state.memory.recent_messages()
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching company documents…"):
                prepared = pipeline.prepare(question, history)
            answer_text = st.write_stream(pipeline.generate(prepared, history))
            result: RAGAnswer = pipeline.finalize(prepared, answer_text)
        except LLMError as exc:
            logger.error("LLM failure: %s", exc)
            st.error(
                "Sorry, no language model is reachable right now.\n\n"
                f"Details: {exc}\n\n"
                "Check your Claude credentials, or start Ollama (`ollama serve`)."
            )
            st.session_state.messages.pop()  # don't keep an unanswered question
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error while answering")
            st.error(f"Something went wrong: {exc}")
            st.session_state.messages.pop()
            return

        render_sources(result.sources)
        if result.provider:
            st.caption(f"Answered by {result.provider}")

    entry = {
        "role": "assistant",
        "content": result.answer,
        "sources": result.sources,
        "provider": result.provider,
        "debug": {
            "question": result.question,
            "standalone_question": result.standalone_question,
            "candidates": prepared.candidates,
            "context": prepared.context,
        },
    }
    st.session_state.messages.append(entry)
    st.session_state.memory.add_turn(question, result.answer)
    if show_debug:
        render_debug(entry)


def main() -> None:
    init_state()
    st.title("📚 Employee Knowledge Assistant")
    st.caption("Ask about leave, benefits, travel, IT and other policies at Nimbus Technologies (fictional company).")

    try:
        pipeline = load_pipeline()
    except IndexNotFoundError as exc:
        sidebar(None)
        st.warning(f"{exc}")
        if st.button("Build the index now"):
            rebuild_index()
        return
    except Exception as exc:  # noqa: BLE001
        logger.exception("Startup failed")
        sidebar(None)
        st.error(f"The assistant could not start: {exc}")
        return

    show_debug = sidebar(pipeline)

    for entry in st.session_state.messages:
        render_message(entry, show_debug)

    if not st.session_state.messages:
        st.markdown("**Try asking:**")
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        for col, q in zip(cols, EXAMPLE_QUESTIONS):
            if col.button(q, width="stretch"):
                st.session_state.pending_question = q
                st.rerun()

    question = st.chat_input("Ask a question about company policies…")
    if st.session_state.pending_question:
        question, st.session_state.pending_question = st.session_state.pending_question, None
    if question and question.strip():
        answer_question(pipeline, question.strip(), show_debug)

    st.caption("Capstone project by Shyam Dafale · IIT Patna × USDC GenAI Development Program")


main()
