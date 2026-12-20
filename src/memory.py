"""Conversation memory: a sliding window over LangChain chat messages."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class ConversationMemory:
    """Keeps the full chat history but exposes only the last `max_turns` exchanges
    to the LLM (a sliding window keeps prompts short and costs predictable)."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._messages: list[BaseMessage] = []

    def add_turn(self, question: str, answer: str) -> None:
        self._messages.extend([HumanMessage(content=question), AIMessage(content=answer)])

    def recent_messages(self) -> list[dict[str, str]]:
        window = self._messages[-2 * self.max_turns :] if self.max_turns > 0 else []
        return [
            {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": str(m.content)}
            for m in window
        ]

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages) // 2
