"""In-memory vector store with planned JSON and NumPy persistence."""

from collections.abc import Sequence
from pathlib import Path


class VectorStore:
    """Hold chunk dictionaries and their embeddings in the same order."""

    def __init__(self) -> None:
        self.chunks: list[dict] = []
        self.embeddings: list[list[float]] = []
        self._source_paths: list[Path] = []

    def add(
        self,
        chunks: Sequence[dict],
        embeddings: Sequence[Sequence[float]],
        *,
        source_path: Path,
    ) -> None:
        """Store aligned chunks and embeddings, replacing rows from the same source file."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match")

        source_path = source_path.resolve()
        new_chunks = [chunk.copy() for chunk in chunks]
        new_embeddings = [list(embedding) for embedding in embeddings]
        kept_indices = [
            index for index, path in enumerate(self._source_paths) if path != source_path
        ]
        kept_paths = [self._source_paths[index] for index in kept_indices]
        self.chunks[:] = [self.chunks[index] for index in kept_indices] + new_chunks
        self.embeddings[:] = [self.embeddings[index] for index in kept_indices] + new_embeddings
        self._source_paths[:] = kept_paths + [source_path] * len(new_chunks)


