from unittest.mock import Mock

from agents.router import RouterAgent
from agents.state import AgentState


def test_ask_for_clarification():
    llm = Mock()
    llm.ask.return_value = {"route": "clarification", "summary": "Missing topic",
                            "clarification": "Which circuit do you mean?"}
    state = RouterAgent(llm).run(AgentState("How does it work?"))
    assert state.route == "clarification"
    assert state.answer == "Which circuit do you mean?"
