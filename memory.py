"""Conversation history scoped to a single session."""

from schemas import ConversationMessage


class ConversationMemory:
    """Hold the messages for one conversation."""

    def __init__(self) -> None:
        self._messages: list[ConversationMessage] = []

    def add_message(self, message: ConversationMessage) -> None:
        """Add a message to the session history."""
        if not isinstance(message, ConversationMessage):
            raise TypeError("message must be a ConversationMessage")
        if not message.content.strip():
            raise ValueError("message content cannot be empty")
        self._messages.append(message)

    def get_messages(self) -> list[ConversationMessage]:
        """Return the session messages in conversation order."""
        return list(self._messages)

    def clear(self) -> None:
        """Remove all messages from this session."""
        self._messages.clear()


class SessionMemory:
    """Manage isolated conversation histories by conversation ID."""

    def __init__(self) -> None:
        self._sessions: dict[str, ConversationMemory] = {}

    def get(self, conversation_id: str) -> ConversationMemory:
        if not conversation_id.strip():
            raise ValueError("conversation_id cannot be empty")
        return self._sessions.setdefault(conversation_id, ConversationMemory())

    def clear(self, conversation_id: str) -> None:
        if conversation_id in self._sessions:
            self._sessions[conversation_id].clear()

    def delete(self, conversation_id: str) -> None:
        self._sessions.pop(conversation_id, None)
