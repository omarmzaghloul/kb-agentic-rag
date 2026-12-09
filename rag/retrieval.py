"""Search and ranking interfaces for the in-memory index."""

import math
import re
from collections import Counter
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
    if not query_embedding:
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
    """Retrieve the top chunks using BM25 lexical ranking."""
    if top_k <= 0:
        return []

    query_terms = re.findall(r"[^\W_]+", query.lower(), flags=re.UNICODE)
    if not query_terms:
        return []

    unique_terms = set(query_terms)
    document_term_counts = []
    document_lengths = []
    for chunk in store.chunks:
        chunk_terms = re.findall(r"[^\W_]+", chunk.text.lower(), flags=re.UNICODE)
        document_lengths.append(len(chunk_terms))
        counts = Counter(chunk_terms)
        document_term_counts.append(counts)
    average_length = (sum(document_lengths) / len(document_lengths)) if document_lengths else 0.0
    document_count = len(store.chunks)
    results: list[RetrievedChunk] = []
    k1 = 1.5
    b = 0.75
    for index, chunk in enumerate(store.chunks):
        score = 0.0
        length = document_lengths[index]
        for term in unique_terms:
            frequency = document_term_counts[index].get(term, 0)
            if frequency == 0:
                continue
            containing = sum(1 for counts in document_term_counts if counts.get(term, 0) > 0)
            inverse_document_frequency = math.log(1.0 + (document_count - containing + 0.5) / (containing + 0.5))
            normalization = frequency + k1 * (1.0 - b + b * length / max(average_length, 1.0))
            score += inverse_document_frequency * (frequency * (k1 + 1.0)) / normalization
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

    k = 60
    candidate_count = max(top_k, len(store.chunks))
    semantic = semantic_search(query_embedding, store, candidate_count)
    keyword = keyword_search(query, store, candidate_count)
    chunks: dict[str, object] = {}
    scores: dict[str, float] = {}
    for rank, result in enumerate(semantic, start=1):
        chunks[result.chunk.id] = result.chunk
        scores[result.chunk.id] = scores.get(result.chunk.id, 0.0) + 1.0 / (k + rank)
    for rank, result in enumerate(keyword, start=1):
        chunks[result.chunk.id] = result.chunk
        scores[result.chunk.id] = scores.get(result.chunk.id, 0.0) + 1.0 / (k + rank)
    combined = [
        RetrievedChunk(chunk=chunk, score=scores[chunk_id])
        for chunk_id, chunk in chunks.items()
    ]
    return rank_top_k(combined, top_k)
