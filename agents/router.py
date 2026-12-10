"""Classification of incoming questions."""

from agents.base import BaseAgent
from agents.state import AgentState


class RouterAgent(BaseAgent):
    """Choose the general, knowledge-based, or clarification path."""

    def __init__(self, llm) -> None:
        self.llm = llm

    def run(self, state: AgentState) -> AgentState:
        result = self.llm.ask(
            "Classify this turn using the conversation. Choose knowledge_based for "
            "subject questions that should be answered from the collection, even if "
            "the facts may be missing. Choose general for greetings or general assistance, "
            "and clarification if the request is ambiguous even with history. Return JSON "
            "with route, summary (one sentence), clarification (a question if needed), "
            "needs_planning (true for multiple independent information needs), and "
            "needs_rewrite (true if retrieval needs context from earlier messages).",
            {"question": state.question, "history": state.messages},
        )
        route = result["route"]
        if route not in ("knowledge_based", "general", "clarification"):
            raise ValueError("Invalid router decision")
        state.route = route
        state.decision = result["summary"]
        state.needs_planning = route == "knowledge_based" and result.get("needs_planning") is True
        state.needs_rewrite = route == "knowledge_based" and result.get("needs_rewrite") is True
        if route == "clarification":
            state.answer = result.get("clarification") or "Which topic are you asking about?"
        return state
