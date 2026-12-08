"""Answer verification before delivery."""

from agents.base import BaseAgent
from agents.state import AgentState


class VerifierAgent(BaseAgent):
    """Check answers, claims, citations, and completeness."""

    def run(self, state: AgentState) -> AgentState:
        """Record whether the answer passes verification."""
        # TODO: Check claims against their cited evidence and assess whether the
        # answer addresses every part of the question.
        raise NotImplementedError
