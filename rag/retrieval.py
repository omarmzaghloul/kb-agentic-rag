"""Search and rank chunks in the in-memory index."""

import re
from collections.abc import Sequence

import numpy as np

from rag.storage import VectorStore
from schemas import RetrievedChunk


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity, with zero similarity for a zero vector."""
    left_vector = np.asarray(left, dtype=float)
    right_vector = np.asarray(right, dtype=float)
    if left_vector.ndim != 1 or left_vector.shape != right_vector.shape:
        raise ValueError("Embeddings must be one-dimensional with matching lengths")

    left_norm = np.hypot.reduce(left_vector, initial=0.0)
    right_norm = np.hypot.reduce(right_vector, initial=0.0)
    if left_norm == 0 or right_norm == 0:
        return 0.0

    similarity = np.dot(left_vector / left_norm, right_vector / right_norm)
    return float(np.clip(similarity, -1.0, 1.0))


def semantic_search(
    query_embedding: Sequence[float], store: VectorStore, top_k: int
) -> list[RetrievedChunk]:
    """Retrieve the top chunks by embedding similarity."""
    if top_k <= 0 or len(query_embedding) == 0:
        return []

    results = [
        RetrievedChunk(chunk, cosine_similarity(query_embedding, embedding))
        for chunk, embedding in zip(store.chunks, store.embeddings, strict=True)
    ]
    return rank_top_k(results, top_k)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


def keyword_search(query: str, store: VectorStore, top_k: int) -> list[RetrievedChunk]:
    """Rank chunks by the number of distinct query words they contain."""
    query_terms = _terms(query)
    if top_k <= 0 or not query_terms:
        return []

    results = []
    for chunk in store.chunks:
        score = len(query_terms & _terms(chunk["text"]))
        if score:
            results.append(RetrievedChunk(chunk, float(score)))
    return rank_top_k(results, top_k)


def rank_top_k(results: Sequence[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    """Return up to the requested number of results in descending score order."""
    return sorted(results, key=lambda result: result.score, reverse=True)[: max(0, top_k)]


def hybrid_search(
    query: str,
    query_embedding: Sequence[float],
    store: VectorStore,
    top_k: int,
) -> list[RetrievedChunk]:
    """Rank chunks by cosine similarity plus the fraction of matched query words."""
    if top_k <= 0:
        return []
    if len(query_embedding) == 0:
        return keyword_search(query, store, top_k)

    query_terms = _terms(query)
    if not query_terms:
        return semantic_search(query_embedding, store, top_k)

    results = []
    for chunk, embedding in zip(store.chunks, store.embeddings, strict=True):
        semantic_score = cosine_similarity(query_embedding, embedding)
        keyword_score = len(query_terms & _terms(chunk["text"])) / len(query_terms)
        results.append(RetrievedChunk(chunk, semantic_score + keyword_score))
    return rank_top_k(results, top_k)
