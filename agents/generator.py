"""Answer drafting and citation selection."""

from agents.base import BaseAgent
from agents.state import AgentState


class GeneratorAgent(BaseAgent):
    """Draft answers from accepted evidence with source citations."""

    def run(self, state: AgentState) -> AgentState:
        """Write the answer and record its citations."""
        # TODO: Use accepted evidence and cite the chunks supporting the answer.
        raise NotImplementedError
