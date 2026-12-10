"""Run the Retriever Agent against a sample PDF."""

from agents.retriever import RetrieverAgent
from agents.state import AgentState
from rag.embeddings import EmbeddingModel
from rag.ingestion import index_document
from rag.retrieval import hybrid_search, keyword_search, semantic_search
from rag.storage import VectorStore
from tools import ToolRegistry


if __name__ == "__main__":
    model = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
    store = VectorStore()
    index_document("data/documents/08_physics_electricity_and_circuits.pdf", model, store)

    registry = ToolRegistry()
    registry.register("semantic_search", semantic_search)
    registry.register("keyword_search", keyword_search)
    registry.register("hybrid_search", hybrid_search)

    state = AgentState(question="What does a voltmeter measure?", retrieval_mode="hybrid", top_k=3)
    state = RetrieverAgent(registry, store, model).run(state)
    for result in state.retrieved_chunks:
        print(result.chunk)
