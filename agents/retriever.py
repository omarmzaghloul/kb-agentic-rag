"""Agent access to knowledge-base retrieval tools."""

from agents.base import BaseAgent
from agents.state import AgentState


class RetrieverAgent(BaseAgent):
    """Execute retrieval tools and collect ranked chunks."""

    def __init__(self, store, embedding_model, mode: str = "hybrid", top_k: int = 5) -> None:
        self.store = store
        self.embedding_model = embedding_model
        self.mode = mode
        self.top_k = top_k

    def run(self, state: AgentState) -> AgentState:
        from rag.retrieval import semantic_search, keyword_search, hybrid_search
        queries = state.queries or [state.question]
        combined: dict[str, object] = {}
        for query in queries:
            query_embedding = self.embedding_model.embed_query(query)
            if self.mode == "semantic":
                results = semantic_search(query_embedding, self.store, self.top_k)
            elif self.mode == "keyword":
                results = keyword_search(query, self.store, self.top_k)
            else:
                results = hybrid_search(query, query_embedding, self.store, self.top_k)
            for result in results:
                existing = combined.get(result.chunk.id)
                if existing is None or result.score > existing.score:
                    combined[result.chunk.id] = result
        state.retrieved_chunks = sorted(combined.values(), key=lambda item: item.score, reverse=True)[:self.top_k]
        state.latest_decision = f"Retrieved {len(state.retrieved_chunks)} chunks using {self.mode} search."
        return state
