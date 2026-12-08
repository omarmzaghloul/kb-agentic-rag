"""Search and ranking interfaces for the in-memory index."""

import math
import re
from collections.abc import Sequence

from rag.storage import VectorStore
from schemas import RetrievedChunk


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity between two embeddings."""
    if len(left) != len(right):
        raise ValueError("Embedding dimensions must match.")

    if not left:
        return 0.0

    left_values = [float(value) for value in left]
    right_values = [float(value) for value in right]
    dot_product = math.fsum(a * b for a, b in zip(left_values, right_values))
    left_norm = math.sqrt(math.fsum(value * value for value in left_values))
    right_norm = math.sqrt(math.fsum(value * value for value in right_values))

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    similarity = dot_product / (left_norm * right_norm)
    return max(-1.0, min(1.0, similarity))


def semantic_search(
    query_embedding: Sequence[float], store: VectorStore, top_k: int
) -> list[RetrievedChunk]:
    """Retrieve the top chunks by embedding similarity."""
    if top_k <= 0:
        return []

    if len(store.chunks) != len(store.embeddings):
        raise ValueError("Chunks and embeddings are not aligned.")

    results = [
        RetrievedChunk(
            chunk=chunk,
            score=cosine_similarity(query_embedding, embedding),
        )
        for chunk, embedding in zip(store.chunks, store.embeddings)
    ]
    return rank_top_k(results, top_k)


def keyword_search(query: str, store: VectorStore, top_k: int) -> list[RetrievedChunk]:
    """Retrieve the top chunks by lexical relevance."""
    if top_k <= 0:
        return []

    query_terms = re.findall(r"[^\W_]+", query.lower(), flags=re.UNICODE)
    if not query_terms:
        return []

    unique_terms = set(query_terms)
    results: list[RetrievedChunk] = []

    for chunk in store.chunks:
        chunk_terms = re.findall(r"[^\W_]+", chunk.text.lower(), flags=re.UNICODE)
        term_counts = {}
        for term in chunk_terms:
            term_counts[term] = term_counts.get(term, 0) + 1

        score = float(sum(term_counts.get(term, 0) for term in unique_terms))
        if score > 0.0:
            results.append(RetrievedChunk(chunk=chunk, score=score))

    return rank_top_k(results, top_k)


def rank_top_k(results: Sequence[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    """Return up to the requested number of results in descending score order."""
    if top_k <= 0:
        return []

    ranked = sorted(
        results,
        key=lambda result: result.score if not math.isnan(result.score) else -math.inf,
        reverse=True,
    )
    return list(ranked[:top_k])


def hybrid_search(
    query: str,
    query_embedding: Sequence[float],
    store: VectorStore,
    top_k: int,
) -> list[RetrievedChunk]:
    """Retrieve the top chunks using lexical and semantic signals together."""
    if top_k <= 0:
        return []

    combined: dict[str, RetrievedChunk] = {}

    for result in semantic_search(query_embedding, store, top_k=max(top_k, len(store.chunks))):
        combined[result.chunk.id] = RetrievedChunk(
            chunk=result.chunk,
            score=result.score,
        )

    for result in keyword_search(query, store, top_k=max(top_k, len(store.chunks))):
        existing = combined.get(result.chunk.id)
        if existing is None:
            combined[result.chunk.id] = RetrievedChunk(
                chunk=result.chunk,
                score=result.score,
            )
        else:
            existing.score += result.score

    return rank_top_k(list(combined.values()), top_k)
