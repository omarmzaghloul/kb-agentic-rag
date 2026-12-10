from pathlib import Path
from unittest.mock import Mock

from agents.retriever import RetrieverAgent
from agents.state import AgentState
from rag.retrieval import keyword_search
from rag.storage import VectorStore
from tools import ToolRegistry


def test_retriever_finds_a_chunk():
    store = VectorStore()
    chunk = {"text": "A voltmeter measures voltage."}
    store.add([chunk], [[1.0]], source_path=Path("physics.pdf"))
    registry = ToolRegistry()
    registry.register("keyword_search", keyword_search)
    state = AgentState(question="voltmeter", retrieval_mode="keyword")
    RetrieverAgent(registry, store, Mock()).run(state)
    assert [result.chunk for result in state.retrieved_chunks] == [chunk]
