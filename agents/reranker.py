"""Relevance-based reranking of retrieved passages."""

from sentence_transformers import CrossEncoder

from agents.base import BaseAgent
from agents.state import AgentState
from schemas import RetrievedChunk


class RerankerAgent(BaseAgent):
    """Order retrieved chunks by relevance to the current question."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model: CrossEncoder | None = None,
    ) -> None:
        self.model = model if model is not None else CrossEncoder(model_name)

    def run(self, state: AgentState) -> AgentState:
        """Update the relevance order of retrieval candidates."""
        if not state.retrieved_chunks:
            return state

        pairs = [
            (state.question, result.chunk["text"])
            for result in state.retrieved_chunks
        ]
        scores = self.model.predict(pairs)
        state.retrieved_chunks = sorted(
            (
                RetrievedChunk(chunk=result.chunk, score=float(score))
                for result, score in zip(state.retrieved_chunks, scores, strict=True)
            ),
            key=lambda result: result.score,
            reverse=True,
        )
        return state
