"""Shared records for source documents, retrieval, and conversation history."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal




@dataclass
class RetrievedChunk:
    """A chunk paired with its score for the current query."""

    chunk: dict
    score: float


@dataclass
class ConversationMessage:
    """A message in a single conversation session."""

    role: Literal["user", "assistant", "system"]
    content: str
