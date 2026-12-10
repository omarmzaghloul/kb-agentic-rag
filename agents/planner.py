"""Planning for questions that benefit from decomposition."""

from agents.base import BaseAgent
from agents.state import AgentState


class PlannerAgent(BaseAgent):
    """Identify questions that need multiple retrieval steps."""

    def __init__(self, llm) -> None:
        self.llm = llm

    def run(self, state: AgentState) -> AgentState:
        result = self.llm.ask(
            "Plan document retrieval. For a simple question return an empty subquestions "
            "list. For a complex one, split every requested part into a short, independently "
            "searchable question. Use history to name the entities. Return JSON with "
            "subquestions (list of strings) and summary (one sentence).",
            {"question": state.question, "history": state.messages},
        )
        parts = result["subquestions"]
        if not isinstance(parts, list) or not all(isinstance(part, str) for part in parts):
            raise ValueError("Expected a list of subquestions")
        state.subquestions = list(dict.fromkeys(part.strip() for part in parts if part.strip()))
        state.queries = state.subquestions.copy() or [state.question]
        state.decision = result["summary"]
        return state
