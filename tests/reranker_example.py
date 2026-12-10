"""Run retrieval followed by cross-encoder reranking on a sample PDF."""

from agents.reranker import RerankerAgent
from agents.retriever import RetrieverAgent
from agents.state import AgentState
from rag.embeddings import EmbeddingModel
from rag.ingestion import index_document
from rag.retrieval import hybrid_search, keyword_search, semantic_search
from rag.storage import VectorStore
from tools import ToolRegistry


if __name__ == "__main__":
    embedding_model = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
    store = VectorStore()
    index_document(
        "data/documents/02_biology_photosynthesis_and_respiration.pdf",
        embedding_model,
        store,
    )

    registry = ToolRegistry()
    registry.register("semantic_search", semantic_search)
    registry.register("keyword_search", keyword_search)
    registry.register("hybrid_search", hybrid_search)

    state = AgentState(
        question="What is the function of stomata?",
        retrieval_mode="hybrid",
        top_k=3,
    )
    state = RetrieverAgent(registry, store, embedding_model).run(state)
    print("Retrieved candidates:")
    for result in state.retrieved_chunks:
        print(f"{result.score:.4f}: {result.chunk['text'][:250]}")

    state = RerankerAgent().run(state)
    print("\nCross-encoder reranked candidates:")
    for result in state.retrieved_chunks:
        print(f"{result.score:.4f}: {result.chunk['text'][:250]}")

    assert all(
        left.score >= right.score
        for left, right in zip(state.retrieved_chunks, state.retrieved_chunks[1:])
    ), "Reranked chunks should be ordered by descending cross-encoder score"
