"""Shared records for source documents, retrieval, and conversation history."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass
class Document:
    """A parsed source document and its path."""

    id: str
    source_path: Path
    text: str


@dataclass
class Chunk:
    """A passage with its source document and optional PDF page number."""

    id: str
    document_id: str
    text: str
    page_number: int | None = None


@dataclass
class RetrievedChunk:
    """A chunk paired with its score for the current query."""

    chunk: Chunk
    score: float


@dataclass
class ConversationMessage:
    """A message in a single conversation session."""

    role: Literal["user", "assistant", "system"]
    content: str
