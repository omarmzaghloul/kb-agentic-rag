from unittest.mock import Mock

from agents.grader import GraderAgent
from agents.state import AgentState
from schemas import RetrievedChunk


def test_only_accepted_sources_count_toward_coverage():
    hit = RetrievedChunk({"chunk_id": "C1", "text": "A voltmeter measures voltage."}, 0.9)
    state = AgentState("Compare the meters.", subquestions=["Voltmeter?", "Ammeter?"], retrieved_chunks=[hit])
    llm = Mock()
    llm.ask.return_value = {"accepted_ids": ["C1"], "sufficient": True, "summary": "One known source",
                            "coverage": {"Voltmeter?": ["C1"], "Ammeter?": ["C9"]}, "missing_information": []}
    GraderAgent(llm).run(state)
    assert state.accepted_evidence == [hit]
    assert not state.evidence_sufficient and state.missing_information == ["Ammeter?"]
