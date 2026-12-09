"""Indexing for local PDF and TXT documents."""

from pathlib import Path

from rag.chunking import chunk_text
from rag.embeddings import EmbeddingModel
from rag.parsing import parse_document as parse_document
from rag.storage import VectorStore
from rag.chunking import chunk_document_pages


def index_document(
    path: Path,
    embedding_model: EmbeddingModel,
    store: VectorStore,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Parse a source file and add its passages and embeddings to the index."""
    document = parse_document(path)
    chunks = chunk_document_pages(document, chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError("Document produced no chunks")
    embeddings = embedding_model.embed_texts([chunk.text for chunk in chunks])
    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count")
    store.replace(document, chunks, embeddings)


def index_documents(
    paths,
    embedding_model: EmbeddingModel,
    store: VectorStore,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> dict:
    """Index a batch and return per-document success/error results."""
    indexed = []
    replaced = []
    errors = []
    for path in paths:
        source = Path(path)
        try:
            existing = store.find_document_id_by_name(source.name)
            if existing:
                replaced.append(source.name)
            index_document(
                source,
                embedding_model,
                store,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            indexed.append(source.name)
        except Exception as exc:
            errors.append({"file": source.name, "error": str(exc)})
    return {
        "indexed": indexed,
        "replaced": replaced,
        "errors": errors,
        "total_documents": len(store.document_sources),
        "total_chunks": len(store.chunks),
    }


def rebuild_index(
    document_paths,
    index_dir: Path,
    embedding_model: EmbeddingModel,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[VectorStore, dict]:
    """Build a fresh store and atomically persist it only after all parses succeed."""
    store = VectorStore()
    result = index_documents(
        document_paths,
        embedding_model,
        store,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    store.save(index_dir)
    return store, result
