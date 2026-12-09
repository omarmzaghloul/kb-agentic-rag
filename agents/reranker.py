"""Relevance-based reranking of retrieved passages."""

from agents.base import BaseAgent
from agents.state import AgentState


class RerankerAgent(BaseAgent):
    """Order retrieved chunks by relevance to the current question."""

    def run(self, state: AgentState) -> AgentState:
        question_terms = set(self._terms(state.question))
        ranked = []
        for result in state.retrieved_chunks:
            chunk_terms = set(self._terms(result.chunk.text))
            overlap = len(question_terms & chunk_terms)
            score = result.score + (overlap * 0.05)
            ranked.append(type(result)(chunk=result.chunk, score=score))
        unique: dict[str, object] = {}
        for result in sorted(ranked, key=lambda item: item.score, reverse=True):
            unique.setdefault(result.chunk.id, result)
        state.retrieved_chunks = list(unique.values())[:10]
        state.latest_decision = f"Reranked and deduplicated {len(state.retrieved_chunks)} candidate chunks."
        return state

    @staticmethod
    def _terms(text: str) -> list[str]:
        import re
        return re.findall(r"[A-Za-z0-9]+", text.lower())
