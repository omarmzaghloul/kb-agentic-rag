"""Streamlit entry point. Run with: python -m streamlit run app.py"""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agents.generator import GeneratorAgent
from agents.grader import GraderAgent
from agents.planner import PlannerAgent
from agents.reranker import RerankerAgent
from agents.retriever import RetrieverAgent
from agents.rewriter import RewriterAgent
from agents.router import RouterAgent
from agents.supervisor import SupervisorAgent
from agents.verifier import VerifierAgent
from gemini import GeminiClient
from rag.embeddings import EmbeddingModel
from rag.retrieval import hybrid_search, keyword_search, semantic_search
from rag.storage import VectorStore
from tools import ToolRegistry
from ui.views import render


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    os.environ.setdefault("USE_TF", "0")
    st.set_page_config(page_title="Academic RAG", layout="wide")
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    store = st.session_state.vector_store

    def load_embedding():
        if "embedding" not in st.session_state:
            st.session_state.embedding = EmbeddingModel(os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"))
        return st.session_state.embedding

    def load_supervisor():
        if "supervisor" not in st.session_state:
            from sentence_transformers import CrossEncoder

            llm = GeminiClient(os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
                               os.getenv("GEMINI_API_KEY", ""))
            registry = ToolRegistry()
            registry.register("keyword_search", keyword_search)
            registry.register("semantic_search", semantic_search)
            registry.register("hybrid_search", hybrid_search)
            retriever = RetrieverAgent(registry, store, load_embedding())
            encoder_name = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            encoder = CrossEncoder(encoder_name)
            st.session_state.supervisor = SupervisorAgent({
                "router": RouterAgent(llm), "planner": PlannerAgent(llm),
                "rewriter": RewriterAgent(llm), "retriever": retriever,
                "reranker": RerankerAgent(model=encoder), "grader": GraderAgent(llm),
                "generator": GeneratorAgent(llm), "verifier": VerifierAgent(llm),
            })
        return st.session_state.supervisor

    render(store, load_embedding, load_supervisor)


if __name__ == "__main__":
    main()
