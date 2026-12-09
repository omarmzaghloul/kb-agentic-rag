"""Coordination for the agent workflow."""

from datetime import datetime

from agents.base import BaseAgent
from agents.state import AgentState
from schemas import AgentExecutionEvent


class SupervisorAgent(BaseAgent):
    """Manage shared state, conditional steps, retry limits, and execution outcomes."""

    def __init__(
        self,
        max_retrieval_attempts: int,
        max_answer_revision_attempts: int,
        router=None,
        planner=None,
        rewriter=None,
        retriever=None,
        reranker=None,
        grader=None,
        generator=None,
        verifier=None,
    ) -> None:
        if max_retrieval_attempts < 1:
            raise ValueError("max_retrieval_attempts must be at least 1")
        if max_answer_revision_attempts < 0:
            raise ValueError("max_answer_revision_attempts cannot be negative")
        self.max_retrieval_attempts = max_retrieval_attempts
        self.max_answer_revision_attempts = max_answer_revision_attempts
        self.router = router
        self.planner = planner
        self.rewriter = rewriter
        self.retriever = retriever
        self.reranker = reranker
        self.grader = grader
        self.generator = generator
        self.verifier = verifier

    def run(self, state: AgentState) -> AgentState:
        """Drive a bounded, conditional workflow."""
        if not state.question.strip():
            state.route = "clarification"

        state = self._execute("Router", self.router, state)
        if state.route == "clarification":
            state.answer = "I need more context or clarification to answer reliably."
            state.grounded = False
            state.answer_verified = True
            return state
        if state.route == "general":
            state = self._execute("Generator", self.generator, state)
            state = self._execute("Verifier", self.verifier, state)
            if state.verification and state.verification.outcome == "revise":
                state = self._execute("Generator", self.generator, state)
                state = self._execute("Verifier", self.verifier, state)
            return state

        if len(state.question.split()) >= 18 or any(
            marker in state.question.lower()
            for marker in (" and ", " compare ", " versus ", " difference ")
        ):
            state = self._execute("Planner", self.planner, state)
        state = self._execute("Rewriter", self.rewriter, state)
        state = self._execute("Retriever", self.retriever, state)
        state = self._execute("Reranker", self.reranker, state)
        state = self._execute("Grader", self.grader, state)

        while not state.evidence_sufficient:
            if state.retrieval_attempts >= self.max_retrieval_attempts:
                state.answer = (
                    "Insufficient evidence: the knowledge-base retrieval retry limit was reached "
                    "and the available documents do not support a reliable answer."
                )
                state.accepted_evidence = []
                state.grounded = False
                state.answer_verified = False
                state.latest_decision = "Stopped after reaching the retrieval retry limit."
                return state
            state = self._execute("Rewriter", self.rewriter, state)
            state = self._execute("Retriever", self.retriever, state)
            state = self._execute("Reranker", self.reranker, state)
            state = self._execute("Grader", self.grader, state)

        state = self._execute("Generator", self.generator, state)
        state = self._execute("Verifier", self.verifier, state)

        while state.verification and state.verification.outcome != "pass":
            if state.verification.outcome == "revise":
                if state.answer_revision_attempts >= self.max_answer_revision_attempts:
                    state.answer = (
                        "Insufficient evidence: the answer revision limit was reached "
                        "and the answer could not be verified against the sources."
                    )
                    state.grounded = False
                    state.answer_verified = False
                    state.latest_decision = "Stopped after reaching the answer revision limit."
                    return state
                state.answer_revision_attempts += 1
                state = self._execute("Generator", self.generator, state)
                state = self._execute("Verifier", self.verifier, state)
            elif state.verification.outcome == "retrieve_more":
                if state.retrieval_attempts >= self.max_retrieval_attempts:
                    state.answer = (
                        "Insufficient evidence: the knowledge-base retrieval retry limit was reached "
                        "and the available documents do not support a reliable answer."
                    )
                    state.grounded = False
                    state.answer_verified = False
                    return state
                state = self._execute("Rewriter", self.rewriter, state)
                state = self._execute("Retriever", self.retriever, state)
                state = self._execute("Reranker", self.reranker, state)
                state = self._execute("Grader", self.grader, state)
                if state.evidence_sufficient:
                    state = self._execute("Generator", self.generator, state)
                    state = self._execute("Verifier", self.verifier, state)
                else:
                    continue
        return state

    def _execute(self, name: str, agent, state: AgentState) -> AgentState:
        started = datetime.now()
        try:
            if agent is None:
                raise RuntimeError(f"{name} agent is not configured")
            result = agent.run(state)
            if not isinstance(result, AgentState):
                raise TypeError(f"{name} agent returned an invalid state")
            event = AgentExecutionEvent.create(
                agent_name=name,
                route_or_action=result.latest_decision,
                decision_summary=result.latest_decision,
                success=True,
                start_time=started,
            )
            result.events.append(event)
            result.event_summaries.append(
                f"{name}: {result.latest_decision}"
            )
            return result
        except Exception as exc:
            state.errors.append(f"{name}: {exc}")
            event = AgentExecutionEvent.create(
                agent_name=name,
                route_or_action="error",
                decision_summary=str(exc),
                success=False,
                error_message=str(exc),
                start_time=started,
            )
            state.events.append(event)
            state.event_summaries.append(f"{name}: failed - {exc}")
            return state
