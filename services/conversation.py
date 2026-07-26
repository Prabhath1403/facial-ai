"""
Conversation manager — per-session message history.

Uses a simple in-memory dict for the prototype. Structured behind an
abstract interface so swapping to Redis or a real DB later doesn't
require changing calling code.
"""

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class ConversationStore(ABC):
    """Abstract interface for conversation storage backends."""

    @abstractmethod
    def get_history(self, session_id: str) -> list[dict]:
        ...

    @abstractmethod
    def append_message(self, session_id: str, role: str, content: str) -> None:
        ...

    @abstractmethod
    def clear(self, session_id: str) -> None:
        ...


class InMemoryConversationStore(ConversationStore):
    """
    Dict-based in-memory store. Fast and zero-dependency.
    Replace with RedisConversationStore or DBConversationStore later.
    """

    def __init__(self):
        self._store: dict[str, list[dict]] = {}

    def get_history(self, session_id: str) -> list[dict]:
        return list(self._store.get(session_id, []))

    def append_message(self, session_id: str, role: str, content: str) -> None:
        if session_id not in self._store:
            self._store[session_id] = []
        self._store[session_id].append({"role": role, "content": content})

    def clear(self, session_id: str) -> None:
        self._store.pop(session_id, None)


# Singleton instance used across the application
conversation_store = InMemoryConversationStore()
