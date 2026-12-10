"""Agent access to knowledge-base retrieval tools."""

from typing import cast

from agents.base import BaseAgent
from agents.state import AgentState
from rag.embeddings import EmbeddingModel
from rag.storage import VectorStore
from schemas import RetrievedChunk
from tools import ToolRegistry


class RetrieverAgent(BaseAgent):
    """Prepare queries and run the selected search through the tool registry."""

    def __init__(
        self, registry: ToolRegistry, store: VectorStore, embedding_model: EmbeddingModel
    ) -> None:
        self.registry = registry
        self.store = store
        self.embedding_model = embedding_model

    def run(self, state: AgentState) -> AgentState:
        """Retrieve ranked candidates for the current queries."""
        state.retrieved_chunks = []
        mode = state.retrieval_mode
        if mode not in ("semantic", "keyword", "hybrid"):
            state.errors.append(f"Unknown retrieval mode: {mode}")
            return state

        tool_name = f"{mode}_search"
        for query in state.queries or [state.question]:
            parameters: dict[str, object] = {"store": self.store, "top_k": state.top_k}
            if mode != "semantic":
                parameters["query"] = query
            if mode != "keyword":
                try:
                    parameters["query_embedding"] = self.embedding_model.embed_query(query)
                except Exception as error:
                    state.errors.append(f"Query embedding failed: {error}")
                    continue

            result = self.registry.execute(tool_name, parameters)
            if result.success:
                state.retrieved_chunks.extend(cast(list[RetrievedChunk], result.output))
            else:
                state.errors.append(result.error or f"{tool_name} failed")
        return state
