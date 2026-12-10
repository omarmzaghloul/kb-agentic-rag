"""Query rewriting for knowledge-base retrieval."""

from agents.base import BaseAgent
from agents.state import AgentState


class RewriterAgent(BaseAgent):
    """Resolve follow-up references and reformulate queries."""

    def __init__(self, llm) -> None:
        self.llm = llm

    def run(self, state: AgentState) -> AgentState:
        result = self.llm.ask(
            "Write standalone search queries. Resolve follow-up references using history. "
            "On retries target the missing facts with new search terms. Preserve the "
            "question's intent and avoid attempted queries. Return JSON with queries "
            "(list of strings) and summary (one sentence).",
            {"question": state.question, "history": state.messages, "plan": state.subquestions,
             "queries": state.queries, "attempted": state.attempted_queries,
             "missing_information": state.missing_information, "feedback": state.feedback},
        )
        queries = result["queries"]
        if not isinstance(queries, list) or not all(isinstance(q, str) for q in queries):
            raise ValueError("Expected a list of rewritten queries")
        seen = {" ".join(q.casefold().split()).rstrip("?!.") for q in state.attempted_queries}
        state.queries = []
        for query in queries:
            key = " ".join(query.casefold().split()).rstrip("?!.")
            if key and key not in seen:
                state.queries.append(query.strip())
                seen.add(key)
        state.decision = result["summary"] if state.queries else "No new query was available."
        return state
