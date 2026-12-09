"""Query rewriting for knowledge-base retrieval."""

from agents.base import BaseAgent
from agents.state import AgentState


class RewriterAgent(BaseAgent):
    """Resolve follow-up references and reformulate queries."""

    def run(self, state: AgentState) -> AgentState:
        sources = state.subquestions or [state.question]
        history_text = " ".join(
            message.content for message in state.messages[-4:]
            if message.role == "user"
        )
        pronouns = {"it", "that", "this", "they", "those", "them"}
        rewritten: list[str] = []
        for query in sources:
            standalone = query.strip()
            words = set(standalone.lower().strip("?!").split())
            if pronouns.intersection(words) and history_text:
                standalone = f"{history_text} {standalone}"
            if standalone.lower() not in {item.lower() for item in rewritten}:
                rewritten.append(standalone)
        if state.evidence_sufficient is False:
            alternatives = [f"{query} evidence details" for query in rewritten]
            for alternative in alternatives:
                if alternative.lower() not in {item.lower() for item in rewritten}:
                    rewritten.append(alternative)
        state.queries = rewritten[:8]
        state.retrieval_attempts += 1
        state.latest_decision = f"Prepared {len(state.queries)} standalone or alternative query/queries."
        return state
