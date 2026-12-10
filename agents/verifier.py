"""Answer verification before delivery."""

from agents.base import BaseAgent
from agents.state import AgentState
from schemas import CITATION


class VerifierAgent(BaseAgent):
    """Check answers, claims, citations, and completeness."""

    def __init__(self, llm) -> None:
        self.llm = llm

    def run(self, state: AgentState) -> AgentState:
        general = state.route == "general"
        passages = [] if general else [hit.chunk for hit in state.accepted_evidence]
        allowed = {passage["chunk_id"] for passage in passages}
        state.citations = list(dict.fromkeys(CITATION.findall(state.answer or "")))
        unknown = [citation for citation in state.citations if citation not in allowed]
        feedback = ""
        if not general and not passages:
            outcome, reason = "retrieve_more", "The answer needs supporting passages."
        elif unknown:
            outcome, reason = "revise", "Remove or correct invalid citations: " + ", ".join(unknown)
        elif not general and not state.citations:
            outcome, reason = "revise", "Cite the supporting chunk IDs after factual claims."
        else:
            if general:
                instruction = "Check that the general answer is accurate and complete in context. Use pass or revise."
            else:
                instruction = (
                    "Verify every factual claim against the passages it cites. Check every part of "
                    "the question for completeness. Choose pass if supported and complete, revise "
                    "if the supplied evidence permits a correction, or retrieve_more if facts are missing."
                )
            result = self.llm.ask(
                instruction + " Return JSON with outcome, reason (one sentence), and feedback "
                "(specific corrections or facts to retrieve).",
                {"question": state.question, "history": state.messages, "subquestions": state.subquestions,
                 "answer": state.answer, "passages": passages},
            )
            outcome, reason = result["outcome"], result["reason"]
            if outcome not in ("pass", "revise", "retrieve_more"):
                raise ValueError("Invalid verification outcome")
            if general and outcome == "retrieve_more":
                outcome = "revise"
            feedback = result.get("feedback")
        state.feedback = feedback or reason
        state.verification = outcome
        state.answer_verified = outcome == "pass"
        state.decision = reason
        return state
