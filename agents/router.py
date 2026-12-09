"""Classification of incoming questions."""

from agents.base import BaseAgent
from agents.state import AgentState


class RouterAgent(BaseAgent):
    """Choose the general, knowledge-based, or clarification path."""

    def run(self, state: AgentState) -> AgentState:
        question = state.question.strip()
        lower = question.lower()
        if not question:
            state.route = "clarification"
            state.latest_decision = "The question is empty and needs clarification."
            return state
        general_markers = (
            "hello", "hi ", "thanks", "what is your name", "how are you",
            "what can you do", "write a poem",
        )
        if lower.strip("!? ") in general_markers or any(lower.startswith(marker) for marker in general_markers):
            state.route = "general"
            state.latest_decision = "The question does not require the document knowledge base."
            return state
        clarification_markers = ("what do you mean", "can you clarify", "i am not sure")
        ambiguous_short = len(question.split()) < 3 or lower in {"it", "that", "this", "they"}
        if any(marker in lower for marker in clarification_markers) or ambiguous_short:
            state.route = "clarification"
            state.latest_decision = "The question is ambiguous or too brief; clarification is needed."
            return state
        state.route = "knowledge_based"
        state.latest_decision = "The question is suitable for knowledge-base retrieval."
        return state
