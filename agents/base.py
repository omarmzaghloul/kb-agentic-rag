"""Common interface for agents in the question-answering workflow."""

from abc import ABC, abstractmethod

from agents.state import AgentState


class BaseAgent(ABC):
    """Define how an agent receives and returns shared state."""

    @abstractmethod
    def run(self, state: AgentState) -> AgentState:
        """Perform the agent's step and return the resulting state."""
        raise NotImplementedError
