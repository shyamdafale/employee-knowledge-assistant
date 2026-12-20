"""Terminal chat with the assistant (useful for quick tests without the UI).

Usage:
    python ask.py                      # interactive chat
    python ask.py "What is the leave policy?" "What about carry-forward?"
    python ask.py --questions-file sample_questions.txt --output sample_outputs/run.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import get_settings
from src.llm import LLMError
from src.logger import setup_logging
from src.memory import ConversationMemory
from src.rag_pipeline import RAGAnswer, RAGPipeline
from src.vectorstore import IndexNotFoundError


def format_answer(result: RAGAnswer) -> str:
    lines = [result.answer, ""]
    if result.standalone_question != result.question:
        lines.append(f"(interpreted as: {result.standalone_question})")
    if result.sources:
        lines.append("Sources:")
        seen = []
        for chunk in result.sources:
            if chunk.location not in seen:
                seen.append(chunk.location)
                lines.append(f"- {chunk.location}")
    if result.provider:
        lines.append(f"[answered by {result.provider}]")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with the Employee Knowledge Assistant in the terminal.")
    parser.add_argument("questions", nargs="*", help="Questions to ask in order (one conversation).")
    parser.add_argument("--questions-file", type=Path, help="Text file with one question per line.")
    parser.add_argument("--output", type=Path, help="Write the transcript as Markdown to this file.")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("WARNING", settings.log_file)

    try:
        pipeline = RAGPipeline.from_settings(settings)
    except IndexNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    questions = list(args.questions)
    if args.questions_file:
        questions += [q.strip() for q in args.questions_file.read_text(encoding="utf-8").splitlines() if q.strip() and not q.startswith("#")]

    memory = ConversationMemory(settings.memory_turns)
    transcript: list[str] = []

    def handle(question: str) -> None:
        try:
            result = pipeline.ask(question, memory.recent_messages())
        except LLMError as exc:
            print(f"ERROR: {exc}\n")
            return
        memory.add_turn(question, result.answer)
        text = format_answer(result)
        print(f"\nYou: {question}\nAssistant: {text}\n")
        transcript.append(f"### Q: {question}\n\n{text}\n")

    if questions:
        for q in questions:
            handle(q)
    else:
        print("Employee Knowledge Assistant - type a question, '/reset' to clear memory, '/quit' to exit.")
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question in {"/quit", "/exit"}:
                break
            if question == "/reset":
                memory.clear()
                print("(conversation cleared)\n")
                continue
            if question:
                handle(question)

    if args.output and transcript:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("# Sample conversation\n\n" + "\n".join(transcript), encoding="utf-8")
        print(f"Transcript written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
