"""Planning for questions that benefit from decomposition."""

from agents.base import BaseAgent
from agents.state import AgentState


class PlannerAgent(BaseAgent):
    """Identify questions that need multiple retrieval steps."""

    def run(self, state: AgentState) -> AgentState:
        """Decide whether the question needs distinct subquestions."""
        # TODO: Decompose complex questions and record the subquestions.
        raise NotImplementedError
