"""Conversation history scoped to a single session."""

from schemas import ConversationMessage


class ConversationMemory:
    """Hold the messages for one conversation."""

    def __init__(self) -> None:
        self._messages: list[ConversationMessage] = []

    def add_message(self, message: ConversationMessage) -> None:
        """Add a message to the session history."""
        # TODO: Append the message to this session's history.
        raise NotImplementedError

    def get_messages(self) -> list[ConversationMessage]:
        """Return the session messages in conversation order."""
        # TODO: Return a snapshot of the session history.
        raise NotImplementedError

    def clear(self) -> None:
        """Remove all messages from this session."""
        # TODO: Clear the stored messages.
        raise NotImplementedError
