from agents.grader import GraderAgent
from agents.generator import GeneratorAgent
from agents.router import RouterAgent
from agents.reranker import RerankerAgent
from agents.state import AgentState
from agents.verifier import VerifierAgent
from rag.embeddings import EmbeddingModel
from rag.storage import VectorStore
from schemas import Chunk, RetrievedChunk


def test_router_routes_and_clarifies():
    router = RouterAgent()
    general = router.run(AgentState(question="hello"))
    knowledge = router.run(AgentState(question="What is gradient descent?"))
    clarification = router.run(AgentState(question="it"))
    assert general.route == "general"
    assert knowledge.route == "knowledge_based"
    assert clarification.route == "clarification"


def test_grader_marks_missing_evidence_insufficient():
    state = AgentState(question="What is quantum gravity?")
    state.subquestions = ["What is quantum gravity?"]
    state.retrieved_chunks = [
        RetrievedChunk(Chunk("c1", "doc", "Images of cats are discussed."), 0.9)
    ]
    result = GraderAgent().run(state)
    assert result.evidence_sufficient is False
    assert result.accepted_evidence == []


def test_reranker_deduplicates():
    state = AgentState(question="learning")
    chunk = Chunk("c1", "doc", "learning learning")
    state.retrieved_chunks = [
        RetrievedChunk(chunk, 0.5),
        RetrievedChunk(chunk, 0.4),
    ]
    result = RerankerAgent().run(state)
    assert len(result.retrieved_chunks) == 1


def test_verifier_rejects_invalid_citation():
    state = AgentState(question="What is learning?", route="knowledge_based")
    state.accepted_evidence = [
        RetrievedChunk(Chunk("c1", "doc", "Learning is an educational process"), 0.9)
    ]
    state.answer = "Learning is an educational process [Source: doc.pdf, Page 1, Chunk: c9]"
    result = VerifierAgent().run(state)
    assert result.verification is not None
    assert result.verification.outcome == "revise"


class FakeLLM:
    def is_configured(self):
        return True

    def chat(self, messages, **kwargs):
        return "Tested general answer"


def test_general_generator_labels_answer():
    state = AgentState(question="Hello", route="general")
    result = GeneratorAgent(FakeLLM()).run(state)
    assert result.answer.startswith("General knowledge answer")
    assert result.grounded is False
