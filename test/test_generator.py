from unittest.mock import Mock

from agents.generator import GeneratorAgent
from agents.state import AgentState
from schemas import RetrievedChunk


def test_answer_from_accepted_evidence():
    hit = RetrievedChunk({"chunk_id": "C1", "text": "A voltmeter measures voltage."}, 1.0)
    state = AgentState("What does a voltmeter measure?", route="knowledge_based", accepted_evidence=[hit])
    llm = Mock()
    llm.ask.return_value = {"answer": "It measures voltage [C1]."}
    GeneratorAgent(llm).run(state)
    assert state.answer == "It measures voltage [C1]." and state.citations == ["C1"]
    assert llm.ask.call_args.args[1]["passages"] == [hit.chunk]
