from unittest.mock import Mock

from agents.reranker import RerankerAgent
from agents.state import AgentState
from schemas import RetrievedChunk


def test_reranker_uses_encoder_scores():
    model = Mock()
    model.predict.return_value = [0.2, 0.9]
    state = AgentState(question="What is voltage?", retrieved_chunks=[
        RetrievedChunk({"text": "gravity"}, 1), RetrievedChunk({"text": "voltage"}, 0)
    ])
    RerankerAgent(model=model).run(state)
    assert [r.chunk["text"] for r in state.retrieved_chunks] == ["voltage", "gravity"]
