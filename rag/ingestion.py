"""Indexing for local PDF and TXT documents."""

from pathlib import Path

from rag.embeddings import EmbeddingModel
from rag.parsing import parse_document as parse_document
from rag.storage import VectorStore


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
