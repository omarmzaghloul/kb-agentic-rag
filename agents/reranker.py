"""Relevance-based reranking of retrieved passages."""

from agents.base import BaseAgent
from agents.state import AgentState


class RerankerAgent(BaseAgent):
    """Order retrieved chunks by relevance to the current question."""

    def run(self, state: AgentState) -> AgentState:
        """Update the relevance order of retrieval candidates."""
        # TODO: Score each candidate against the question and any subquestions.
        raise NotImplementedError
