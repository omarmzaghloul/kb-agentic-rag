"""Parsing and indexing for local PDF and TXT documents."""

from pathlib import Path

from rag.embeddings import EmbeddingModel
from rag.storage import VectorStore
from schemas import Document


def parse_document(path: Path) -> Document:
    """Read a supported source file into a document record."""
    # TODO: Extract text from PDF and TXT files and retain source information.
    raise NotImplementedError


def index_document(
    path: Path,
    embedding_model: EmbeddingModel,
    store: VectorStore,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Parse a source file and add its passages and embeddings to the index."""
    # TODO: Chunk the text, embed the chunks, normalize the embeddings, and
    # store the document metadata with the aligned chunks and vectors.
    raise NotImplementedError
