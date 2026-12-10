from unittest.mock import Mock

from agents.generator import GeneratorAgent
from agents.router import RouterAgent
from agents.state import AgentState
from agents.supervisor import SupervisorAgent
from agents.verifier import VerifierAgent


def test_general_answer_is_revised_and_verified():
    llm = Mock()
    llm.ask.side_effect = [
        {"route": "general", "summary": "Greeting"}, {"answer": "Hi."},
        {"outcome": "revise", "reason": "Address the user's question."},
        {"answer": "Hello! How can I help?"}, {"outcome": "pass", "reason": "Complete."},
    ]
    supervisor = SupervisorAgent({
        "router": RouterAgent(llm), "generator": GeneratorAgent(llm), "verifier": VerifierAgent(llm)
    })
    state = supervisor.run(AgentState("Hello, can you help?"))
    assert state.status == "answered" and state.answer_revision_attempts == 1
    assert [event["agent"] for event in state.events] == [
        "router", "generator", "verifier", "generator", "verifier"
    ]
