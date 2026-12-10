from unittest.mock import Mock

from agents.rewriter import RewriterAgent
from agents.state import AgentState
from schemas import ConversationMessage


def test_rewrite_follow_up_after_failed_search():
    llm = Mock()
    llm.ask.return_value = {"queries": ["voltmeter?", "voltmeter connections"], "summary": "Target wiring"}
    state = AgentState("How is it connected?", messages=[ConversationMessage("user", "What is a voltmeter?")],
                       attempted_queries=["Voltmeter"], missing_information=["wiring"])
    assert RewriterAgent(llm).run(state).queries == ["voltmeter connections"]
    assert llm.ask.call_args.args[1]["history"] == state.messages
