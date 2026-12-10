"""Conditional agent workflow for a single conversation turn."""

from time import perf_counter

from agents.base import BaseAgent
from agents.state import AgentState
from schemas import RetrievedChunk


def prepare_evidence(results: list[RetrievedChunk], context_budget: int) -> list[RetrievedChunk]:
    """Give unique ranked passages answer-local citation IDs within a text budget."""
    seen = set()
    evidence = []
    remaining = context_budget
    for result in results:
        if remaining <= 0:
            break
        chunk = result.chunk
        text = chunk["text"].strip()
        if not text or text in seen:
            continue
        seen.add(text)
        excerpt = text[:remaining]
        labeled = dict(chunk, text=excerpt, chunk_id=f"C{len(evidence) + 1}")
        evidence.append(RetrievedChunk(labeled, result.score))
        remaining -= len(excerpt)
    return evidence


class SupervisorAgent(BaseAgent):
    def __init__(
        self, agents: dict[str, BaseAgent], max_retrieval_attempts: int = 3,
        max_answer_revision_attempts: int = 1,
    ) -> None:
        self.agents = agents
        self.max_retrieval_attempts = max_retrieval_attempts
        self.max_answer_revision_attempts = max_answer_revision_attempts

    def _step(self, name: str, state: AgentState) -> None:
        start = perf_counter()
        error_count = len(state.errors)
        state.decision = ""
        try:
            self.agents[name].run(state)
            if name in ("retriever", "reranker"):
                state.decision = f"{len(state.retrieved_chunks)} candidate chunks"
        except Exception as error:
            state.errors.append(f"{name}: {error}")
            raise
        finally:
            state.events.append({
                "agent": name,
                "decision": state.decision,
                "duration_ms": round((perf_counter() - start) * 1000, 2),
                "retrieval_round": state.retrieval_attempts,
                "revision": state.answer_revision_attempts,
                "errors": state.errors[error_count:],
            })

    def run(self, state: AgentState) -> AgentState:
        candidates: list[RetrievedChunk] = []
        try:
            self._step("router", state)
            if state.route == "clarification":
                state.status = "clarification"
                return state

            retrieve = state.route == "knowledge_based"
            if retrieve and state.needs_planning:
                self._step("planner", state)

            while True:
                if retrieve:
                    if state.retrieval_attempts >= self.max_retrieval_attempts:
                        state.status = "insufficient_evidence"
                        break
                    if state.needs_rewrite or state.retrieval_attempts:
                        self._step("rewriter", state)
                    else:
                        state.queries = state.queries or state.subquestions or [state.question]
                    if not state.queries:
                        state.status = "insufficient_evidence"
                        break

                    state.retrieval_attempts += 1
                    state.attempted_queries.extend(state.queries)
                    self._step("retriever", state)
                    candidates.extend(state.retrieved_chunks)
                    state.retrieved_chunks = candidates.copy()
                    self._step("reranker", state)
                    state.retrieved_chunks = prepare_evidence(state.retrieved_chunks, state.context_budget)
                    self._step("grader", state)
                    if not state.evidence_sufficient:
                        continue
                    # A new evidence set has its own citation numbering.
                    state.answer = None
                    state.citations = []

                self._step("generator", state)
                self._step("verifier", state)
                if state.verification == "pass":
                    state.status = "answered"
                    return state
                if state.verification == "retrieve_more":
                    state.route = "knowledge_based"
                    state.needs_rewrite = True
                    if state.feedback:
                        state.missing_information = [state.feedback]
                    retrieve = True
                    continue
                if state.answer_revision_attempts >= self.max_answer_revision_attempts:
                    state.status = "failed"
                    break
                state.answer_revision_attempts += 1
                retrieve = False
        except Exception:
            # The failing step has already recorded its error and duration.
            state.status = "failed"

        state.citations = []
        state.answer_verified = False
        if state.status == "insufficient_evidence":
            state.evidence_sufficient = False
            gaps = " ".join(state.missing_information)
            state.answer = f"Insufficient evidence in the indexed documents. {gaps}".strip()
        else:
            reason = state.errors[-1] if state.errors else state.feedback
            state.answer = f"Unable to produce a verified answer. {reason}".strip()
        return state
