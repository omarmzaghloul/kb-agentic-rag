"""Indexing for local PDF and TXT documents."""

from pathlib import Path

from rag.chunking import chunk_text
from rag.embeddings import EmbeddingModel
from rag.parsing import parse_document as parse_document
from rag.storage import VectorStore
from schemas import Chunk


def index_document(
    path: Path,
    embedding_model: EmbeddingModel,
    store: VectorStore,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Index a source file, replacing any previous chunks for that document."""
    document = parse_document(path)
    passages = chunk_text(document.text, chunk_size, chunk_overlap)
    chunks = [
        Chunk(id=f"{document.id}_chunk_{index}", document_id=document.id, text=passage)
        for index, passage in enumerate(passages, start=1)
    ]
    embeddings = embedding_model.embed_texts(passages)
    store.add(document, chunks, embeddings, replace_existing=True)
