"""Search and ranking interfaces for the in-memory index."""

from collections.abc import Sequence

from rag.storage import VectorStore
from schemas import RetrievedChunk


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity between two embeddings."""
    # TODO: Compute cosine similarity and define how to handle zero vectors.
    raise NotImplementedError


def semantic_search(
    query_embedding: Sequence[float], store: VectorStore, top_k: int
) -> list[RetrievedChunk]:
    """Retrieve the top chunks by embedding similarity."""
    # TODO: Score the stored embeddings against the query and rank the results.
    raise NotImplementedError


def keyword_search(query: str, store: VectorStore, top_k: int) -> list[RetrievedChunk]:
    """Retrieve the top chunks by lexical relevance."""
    # TODO: Score chunk text against the query and rank the results.
    raise NotImplementedError


def rank_top_k(results: Sequence[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    """Return up to the requested number of results in descending score order."""
    # TODO: Rank scored chunks and return the top results.
    raise NotImplementedError


def hybrid_search(
    query: str,
    query_embedding: Sequence[float],
    store: VectorStore,
    top_k: int,
) -> list[RetrievedChunk]:
    """Retrieve the top chunks using lexical and semantic signals together."""
    # TODO: Combine the two search signals and rank the resulting candidates.
    raise NotImplementedError
