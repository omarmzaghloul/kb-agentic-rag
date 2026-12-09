"""In-memory vector store with planned JSON and NumPy persistence."""

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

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
        *,
        replace_existing: bool = False,
    ) -> None:
        """Add aligned chunks and embeddings, optionally replacing a document's rows."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must contain the same number of rows.")

        chunk_list = list(chunks)
        try:
            embedding_list = [[float(value) for value in embedding] for embedding in embeddings]
        except (TypeError, ValueError) as error:
            raise ValueError("Embeddings must contain numeric values.") from error

        for chunk in chunk_list:
            if chunk.document_id != document.id:
                raise ValueError(
                    f"Chunk {chunk.id!r} belongs to document {chunk.document_id!r}, "
                    f"not {document.id!r}."
                )

        if embedding_list:
            dimensions = len(embedding_list[0])
            if dimensions == 0:
                raise ValueError("Chunk embeddings cannot be empty.")
            if any(len(embedding) != dimensions for embedding in embedding_list):
                raise ValueError("All embeddings must have the same dimensions.")

        if self.embeddings:
            dimensions = len(self.embeddings[0])
            if any(len(embedding) != dimensions for embedding in embedding_list):
                raise ValueError("New embeddings do not match the existing index dimensions.")

        if replace_existing and document.id in self.document_sources:
            retained = [
                (chunk, embedding)
                for chunk, embedding in zip(self.chunks, self.embeddings, strict=True)
                if chunk.document_id != document.id
            ]
            self.chunks = [chunk for chunk, _ in retained]
            self.embeddings = [embedding for _, embedding in retained]

        self.document_sources[document.id] = document.source_path
        self.chunks.extend(chunk_list)
        self.embeddings.extend(embedding_list)

    def replace(
        self,
        document: Document,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Replace an existing document and its chunks atomically in memory."""
        matching_chunk_ids = [
            chunk.id for chunk in self.chunks if chunk.document_id == document.id
        ]
        if matching_chunk_ids:
            self.delete_document(document.id)
        self.add(document, chunks, embeddings)

    def find_document_id_by_name(self, name: str) -> str | None:
        for document_id, source_path in self.document_sources.items():
            if source_path.name == name:
                return document_id
        return None

    def delete_document(self, document_id: str) -> None:
        if document_id not in self.document_sources:
            return
        chunk_ids = [chunk.id for chunk in self.chunks if chunk.document_id == document_id]
        self.delete(chunk_ids)
        self.document_sources.pop(document_id, None)

    def delete(self, chunk_ids: Sequence[str]) -> None:
        """Delete the specified chunks and the corresponding embedding rows."""
        ids = set(chunk_ids)
        if not ids:
            return

        if len(self.chunks) != len(self.embeddings):
            raise ValueError("Chunks and embeddings are not aligned.")

        retained_chunks: list[Chunk] = []
        retained_embeddings: list[list[float]] = []

        for index, chunk in enumerate(self.chunks):
            if chunk.id not in ids:
                retained_chunks.append(chunk)
                retained_embeddings.append(self.embeddings[index])

        self.chunks = retained_chunks
        self.embeddings = retained_embeddings

    def load(self, index_dir: Path) -> None:
        """Load document metadata, chunks, and embeddings into memory."""
        index_dir = Path(index_dir)
        documents_path = index_dir / "documents.json"
        chunks_path = index_dir / "chunks.json"
        embeddings_path = index_dir / "embeddings.npy"

        missing = [
            path.name
            for path in (documents_path, chunks_path, embeddings_path)
            if not path.is_file()
        ]
        if missing:
            if len(missing) == 3:
                self.document_sources = {}
                self.chunks = []
                self.embeddings = []
                return
            raise FileNotFoundError(f"Missing index files: {', '.join(missing)}")

        with documents_path.open("r", encoding="utf-8") as file:
            documents_data = json.load(file)
        with chunks_path.open("r", encoding="utf-8") as file:
            chunks_data = json.load(file)

        if not isinstance(documents_data, list):
            raise ValueError("documents.json must contain a JSON list.")
        if not isinstance(chunks_data, list):
            raise ValueError("chunks.json must contain a JSON list.")

        document_sources: dict[str, Path] = {}
        for item in documents_data:
            if not isinstance(item, dict) or "id" not in item or "source_path" not in item:
                raise ValueError("Invalid document metadata in documents.json.")
            document_sources[str(item["id"])] = Path(item["source_path"])

        chunks: list[Chunk] = []
        for item in chunks_data:
            if not isinstance(item, dict):
                raise ValueError("Invalid chunk metadata in chunks.json.")
            try:
                chunk = Chunk(
                    id=str(item["id"]),
                    document_id=str(item["document_id"]),
                    text=str(item["text"]),
                    page_number=item.get("page_number"),
                    source_name=item.get("source_name"),
                )
            except KeyError as error:
                raise ValueError(
                    f"Missing chunk field {error.args[0]!r} in chunks.json."
                ) from error
            chunks.append(chunk)

        embedding_matrix = np.load(embeddings_path, allow_pickle=False)
        if embedding_matrix.ndim != 2:
            raise ValueError("embeddings.npy must contain a two-dimensional matrix.")

        if len(chunks) != embedding_matrix.shape[0]:
            raise ValueError("Chunks and embeddings are not aligned.")
        if len(chunks) > 0 and embedding_matrix.shape[1] == 0:
            raise ValueError("Chunk embeddings cannot be empty.")

        embeddings = embedding_matrix.astype(float).tolist()
        for chunk in chunks:
            if chunk.document_id not in document_sources:
                raise ValueError(
                    f"Chunk {chunk.id!r} references unknown document {chunk.document_id!r}."
                )

        self.document_sources = document_sources
        self.chunks = chunks
        self.embeddings = embeddings

    def save(self, index_dir: Path) -> None:
        """Persist the current index to the configured directory."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        if len(self.chunks) != len(self.embeddings):
            raise ValueError("Chunks and embeddings are not aligned.")

        dimensions = {len(embedding) for embedding in self.embeddings}
        if len(dimensions) > 1:
            raise ValueError("All embeddings must have the same dimensions.")

        documents_data = [
            {"id": document_id, "source_path": str(source_path)}
            for document_id, source_path in sorted(self.document_sources.items())
        ]
        chunks_data = [
            {
                "id": chunk.id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "page_number": chunk.page_number,
                "source_name": chunk.source_name,
            }
            for chunk in self.chunks
        ]

        # Write all three files in a temporary directory, then replace the final
        # files only after serialization succeeds.
        with tempfile.TemporaryDirectory(dir=index_dir) as temporary:
            temporary_dir = Path(temporary)
            with (temporary_dir / "documents.json").open("w", encoding="utf-8") as file:
                json.dump(documents_data, file, ensure_ascii=False, indent=2)
            with (temporary_dir / "chunks.json").open("w", encoding="utf-8") as file:
                json.dump(chunks_data, file, ensure_ascii=False, indent=2)
            if self.embeddings:
                embedding_matrix = np.asarray(self.embeddings, dtype=np.float32)
            else:
                embedding_matrix = np.empty((0, 0), dtype=np.float32)
            np.save(temporary_dir / "embeddings.npy", embedding_matrix)
            for name in ("documents.json", "chunks.json", "embeddings.npy"):
                os.replace(temporary_dir / name, index_dir / name)
