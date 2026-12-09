"""Planning for questions that benefit from decomposition."""

from agents.base import BaseAgent
from agents.state import AgentState


class PlannerAgent(BaseAgent):
    """Identify questions that need multiple retrieval steps."""

    def run(self, state: AgentState) -> AgentState:
        question = state.question.strip()
        conjunction_words = (" and ", " also ", " compare ", " versus ", " difference ", " between ")
        complex = sum(marker in question.lower() for marker in conjunction_words) >= 1 or len(question.split()) >= 18
        if complex:
            parts = [
                part.strip().rstrip(" .")
                for part in __import__("re").split(r"\band\b|;|\\?|", question, flags=__import__("re").IGNORECASE)
                if part.strip().rstrip(" .")
            ]
            subquestions = parts[:4] if len(parts) > 1 else [question]
        else:
            subquestions = [question]
        state.subquestions = subquestions
        state.latest_decision = (
            f"Split the question into {len(subquestions)} retrieval subquestion(s)."
            if complex else "Used the question directly without unnecessary decomposition."
        )
        return state
