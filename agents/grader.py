"""Assessment of candidate evidence."""

from agents.base import BaseAgent
from agents.state import AgentState


class GraderAgent(BaseAgent):
    """Assess evidence relevance, sufficiency, and coverage."""

    def run(self, state: AgentState) -> AgentState:
        from schemas import GradingResult
        subquestions = state.subquestions or [state.question]
        accepted = []
        rejected = []
        covered = []
        missing = []
        for subquestion in subquestions:
            terms = set(self._terms(subquestion))
            best = None
            best_overlap = 0
            for result in state.retrieved_chunks:
                overlap = len(terms & set(self._terms(result.chunk.text)))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best = result
            if best is not None and best_overlap > 0:
                covered.append(subquestion)
            else:
                missing.append(subquestion)
        for result in state.retrieved_chunks:
            if any(set(self._terms(subquestion)) & set(self._terms(result.chunk.text))
                   for subquestion in subquestions):
                accepted.append(result)
            else:
                rejected.append(result)
        sufficient = bool(accepted) and not missing
        reason = (
            "Retrieved evidence covers the question."
            if sufficient
            else "Evidence is incomplete or insufficient for: " + "; ".join(missing or ["the current question"])
        )
        state.accepted_evidence = accepted
        state.retrieved_chunks = accepted + rejected
        state.evidence_sufficient = sufficient
        state.grading = GradingResult(
            sufficient=sufficient,
            accepted_chunks=accepted,
            rejected_chunks=rejected,
            covered_subquestions=covered,
            missing_subquestions=missing,
            reason=reason,
        )
        state.latest_decision = reason
        return state

    @staticmethod
    def _terms(text: str) -> list[str]:
        import re
        return [term for term in re.findall(r"[A-Za-z0-9]+", text.lower()) if len(term) > 2]
