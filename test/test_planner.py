from unittest.mock import Mock

from agents.planner import PlannerAgent
from agents.state import AgentState


def test_plan_searches():
    parts = ["What is current?", "What is voltage?"]
    llm = Mock()
    llm.ask.return_value = {"subquestions": parts, "summary": "Compare two quantities"}
    state = PlannerAgent(llm).run(AgentState("Compare current and voltage."))
    assert state.subquestions == state.queries == parts
