"""Classification of incoming questions."""

from agents.base import BaseAgent
from agents.state import AgentState


class RouterAgent(BaseAgent):
    """Choose the general, knowledge-based, or clarification path."""

    def run(self, state: AgentState) -> AgentState:
        """Classify the question and record the selected route."""
        # TODO: Use the question and conversation context to choose a route.
        raise NotImplementedError
