"""Conversation history scoped to a single session."""

from schemas import ConversationMessage


class ConversationMemory:
    """Hold the messages for one conversation."""

    def __init__(self) -> None:
        self._messages: list[ConversationMessage] = []

    def add_message(self, message: ConversationMessage) -> None:
        """Add a message to the session history."""
        self._messages.append(message)

    def get_messages(self) -> list[ConversationMessage]:
        """Return the session messages in conversation order."""
        return self._messages.copy()

    def clear(self) -> None:
        """Remove all messages from this session."""
        self._messages.clear()
