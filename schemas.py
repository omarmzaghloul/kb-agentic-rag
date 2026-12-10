"""Shared citation format and records for retrieval and conversation history."""

import re
from dataclasses import dataclass
from typing import Literal


CITATION = re.compile(r"\[([A-Z]+[0-9]+[^\[\]\n]*)\]")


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
