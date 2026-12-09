"""Answer verification before delivery."""

from agents.base import BaseAgent
from agents.state import AgentState


class VerifierAgent(BaseAgent):
    """Check answers, claims, citations, and completeness."""

    def run(self, state: AgentState) -> AgentState:
        from schemas import VerificationResult
        import re
        if state.route == "general":
            valid = "General knowledge answer — not grounded" in (state.answer or "")
            outcome = "pass" if valid else "revise"
            state.verification = VerificationResult(
                outcome=outcome,
                reason="General answer is properly labeled." if valid else "General answer needs the required label.",
            )
            state.answer_verified = valid
            state.latest_decision = state.verification.reason
            return state

        evidence_ids = {item.chunk.id for item in state.accepted_evidence}
        invalid = []
        for match in re.findall(r"Chunk:\s*([^,\]\s]+)", state.answer or ""):
            if match not in evidence_ids:
                invalid.append(match)
        for match in re.findall(r"\[Source:[^\]]+\]", state.answer or ""):
            if not re.search(r"Chunk:\s*([^\],]+)", match):
                invalid.append(match)
        if invalid:
            outcome = "revise"
            reason = "The answer contains citations that do not match accepted evidence."
        elif not state.accepted_evidence:
            outcome = "retrieve_more"
            reason = "No accepted evidence is available."
        elif not state.answer or "Insufficient evidence" in state.answer:
            outcome = "retrieve_more"
            reason = "The answer does not provide sufficient grounded content."
        else:
            outcome = "pass"
            reason = "Citations match accepted evidence and the answer is evidence-grounded."
        state.verification = VerificationResult(
            outcome=outcome,
            reason=reason,
            invalid_citations=invalid,
        )
        state.answer_verified = outcome == "pass"
        state.latest_decision = reason
        return state
