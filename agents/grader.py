"""Assessment of candidate evidence."""

from agents.base import BaseAgent
from agents.state import AgentState


class GraderAgent(BaseAgent):
    """Assess evidence relevance, sufficiency, and coverage."""

    def run(self, state: AgentState) -> AgentState:
        """Select relevant evidence and record whether it covers the question."""
        # TODO: Evaluate the evidence for the question and each subquestion.
        raise NotImplementedError
