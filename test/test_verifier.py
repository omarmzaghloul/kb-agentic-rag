from unittest.mock import Mock

from agents.state import AgentState
from agents.verifier import VerifierAgent
from schemas import RetrievedChunk


def test_verify_grounding_and_citation_ids():
    hit = RetrievedChunk({"chunk_id": "C1", "text": "A voltmeter measures voltage."}, 1.0)
    state = AgentState("What does it measure?", answer="Voltage [C1].", accepted_evidence=[hit])
    llm = Mock()
    llm.ask.return_value = {"outcome": "pass", "reason": "The source supports the answer."}
    verifier = VerifierAgent(llm)
    assert verifier.run(state).answer_verified
    state.answer = "Voltage [C99]."
    assert verifier.run(state).verification == "revise"
    llm.ask.assert_called_once()
