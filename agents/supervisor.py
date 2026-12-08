"""Coordination for the agent workflow."""

from agents.base import BaseAgent
from agents.state import AgentState


class SupervisorAgent(BaseAgent):
    """Manage shared state, conditional steps, retry limits, and execution outcomes."""

    def __init__(
        self,
        max_retrieval_attempts: int,
        max_answer_revision_attempts: int,
    ) -> None:
        self.max_retrieval_attempts = max_retrieval_attempts
        self.max_answer_revision_attempts = max_answer_revision_attempts

    def run(self, state: AgentState) -> AgentState:
        """Drive the workflow using the latest state from each agent."""
        # TODO: Select steps from the route and agent outputs, enforce both retry
        # limits, and record failures and execution events on the shared state.
        raise NotImplementedError
