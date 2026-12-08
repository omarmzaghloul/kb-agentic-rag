"""In-memory vector store with planned JSON and NumPy persistence."""

from collections.abc import Sequence
from pathlib import Path

from schemas import Chunk, Document


class VectorStore:
    """Hold chunks and their embeddings in the same order."""

    def __init__(self) -> None:
        self.document_sources: dict[str, Path] = {}
        self.chunks: list[Chunk] = []
        self.embeddings: list[list[float]] = []

    def add(
        self,
        document: Document,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Add document metadata and matching chunks and embeddings."""
        # TODO: Record document metadata and add aligned chunks and vectors.
        raise NotImplementedError

    def delete(self, chunk_ids: Sequence[str]) -> None:
        """Delete the specified chunks and the corresponding embedding rows."""
        # TODO: Remove matching chunks and embeddings while preserving alignment.
        raise NotImplementedError

    def load(self, index_dir: Path) -> None:
        """Load document metadata, chunks, and embeddings into memory."""
        # TODO: Read the JSON and NumPy files and verify the index is aligned.
        raise NotImplementedError

    def save(self, index_dir: Path) -> None:
        """Persist the current index to the configured directory."""
        # TODO: Write documents.json, chunks.json, and embeddings.npy.
        raise NotImplementedError
