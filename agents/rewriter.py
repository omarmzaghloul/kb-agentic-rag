"""Query rewriting for knowledge-base retrieval."""

from agents.base import BaseAgent
from agents.state import AgentState


class RewriterAgent(BaseAgent):
    """Resolve follow-up references and reformulate queries."""

    def run(self, state: AgentState) -> AgentState:
        """Create standalone retrieval queries from the question or plan."""
        # TODO: Use conversation history to resolve references before rewriting.
        raise NotImplementedError
