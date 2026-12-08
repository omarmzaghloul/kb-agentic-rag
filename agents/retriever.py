"""Agent access to knowledge-base retrieval tools."""

from agents.base import BaseAgent
from agents.state import AgentState


class RetrieverAgent(BaseAgent):
    """Execute retrieval tools and collect ranked chunks."""

    def run(self, state: AgentState) -> AgentState:
        """Retrieve ranked candidates for the current queries."""
        # TODO: Execute the selected retrieval tools and store the ranked chunks.
        raise NotImplementedError
