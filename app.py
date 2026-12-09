"""Streamlit application for the Knowledge Base Agentic RAG project."""

import json
import os
import shutil
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agents.grader import GraderAgent
from agents.generator import GeneratorAgent
from agents.planner import PlannerAgent
from agents.reranker import RerankerAgent
from agents.retriever import RetrieverAgent
from agents.rewriter import RewriterAgent
from agents.router import RouterAgent
from agents.state import AgentState
from agents.supervisor import SupervisorAgent
from agents.verifier import VerifierAgent
from llm import LLMClient
from evaluation import load_test_dataset, run_evaluation
from rag.embeddings import EmbeddingModel
from rag.ingestion import index_documents, rebuild_index
from rag.storage import VectorStore
from schemas import ConversationMessage
from memory import SessionMemory


ROOT = Path(__file__).resolve().parent
DOCUMENT_DIR = ROOT / "data" / "documents"
INDEX_DIR = ROOT / "data" / "index"
DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def get_embedding_model(model_name: str) -> EmbeddingModel:
    return EmbeddingModel(model_name)


@st.cache_resource
def get_store() -> VectorStore:
    store = VectorStore()
    try:
        store.load(INDEX_DIR)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.session_state.setdefault("index_errors", []).append(str(exc))
    return store


def get_settings() -> dict:
    return st.session_state.setdefault("retrieval_settings", {
        "top_k": 5,
        "mode": "Hybrid",
        "chunk_size": 800,
        "chunk_overlap": 100,
    })


def build_supervisor(store: VectorStore, model: EmbeddingModel) -> SupervisorAgent:
    settings = get_settings()
    llm = LLMClient()
    return SupervisorAgent(
        max_retrieval_attempts=int(os.getenv("MAX_RETRIEVAL_ATTEMPTS", "2")),
        max_answer_revision_attempts=int(os.getenv("MAX_REVISION_ATTEMPTS", "2")),
        router=RouterAgent(),
        planner=PlannerAgent(),
        rewriter=RewriterAgent(),
        retriever=RetrieverAgent(store, model, settings["mode"].lower(), settings["top_k"]),
        reranker=RerankerAgent(),
        grader=GraderAgent(),
        generator=GeneratorAgent(llm),
        verifier=VerifierAgent(),
    )


st.set_page_config(page_title="Knowledge Base Agentic RAG", layout="wide")
st.title("Knowledge Base Agentic RAG")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())
if "memory" not in st.session_state:
    st.session_state.memory = SessionMemory()
if "latest_state" not in st.session_state:
    st.session_state.latest_state = None

store = get_store()
model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

screen = st.sidebar.radio(
    "Navigation",
    ["Knowledge Base", "Chat", "Sources", "Agent Activity", "Retrieval Settings", "Evaluation"],
)

if screen == "Knowledge Base":
    st.header("Knowledge Base")
    uploaded = st.file_uploader(
        "Upload PDF or TXT documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Index uploaded documents", type="primary"):
        destinations = []
        for uploaded_file in uploaded:
            destination = DOCUMENT_DIR / uploaded_file.name
            with destination.open("wb") as file:
                file.write(uploaded_file.getbuffer())
            destinations.append(destination)
        try:
            model = get_embedding_model(model_name)
            settings = get_settings()
            result = index_documents(
                destinations,
                model,
                store,
                chunk_size=settings["chunk_size"],
                chunk_overlap=settings["chunk_overlap"],
            )
            store.save(INDEX_DIR)
            st.success(f"Indexed {len(result['indexed'])} document(s); {result['total_chunks']} chunks in the index.")
            if result["replaced"]:
                st.info("Replaced: " + ", ".join(result["replaced"]))
            if result["errors"]:
                st.error("Indexing errors:")
                for error in result["errors"]:
                    st.write(f"{error['file']}: {error['error']}")
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Documents", len(store.document_sources))
    col2.metric("Chunks", len(store.chunks))
    col3.metric("Status", "Ready" if store.chunks else "Empty")

    st.subheader("Indexed documents")
    if not store.document_sources:
        st.info("No documents have been indexed.")
    for document_id, source_path in sorted(store.document_sources.items()):
        columns = st.columns([5, 2, 1])
        columns[0].write(source_path.name)
        columns[1].write(document_id)
        if columns[2].button("Remove", key=f"remove_{document_id}"):
            store.delete_document(document_id)
            try:
                store.save(INDEX_DIR)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not delete document: {exc}")

    if st.button("Rebuild entire index"):
        paths = [
            path for path in DOCUMENT_DIR.iterglob("*")
            if path.suffix.lower() in {".pdf", ".txt"}
        ]
        try:
            model = get_embedding_model(model_name)
            rebuilt, result = rebuild_index(
                paths,
                INDEX_DIR,
                model,
                chunk_size=get_settings()["chunk_size"],
                chunk_overlap=get_settings()["chunk_overlap"],
            )
            store.document_sources = rebuilt.document_sources
            store.chunks = rebuilt.chunks
            store.embeddings = rebuilt.embeddings
            st.success(f"Rebuilt index: {len(store.chunks)} chunks.")
            if result["errors"]:
                st.error("Rebuild encountered errors:")
                for error in result["errors"]:
                    st.write(f"{error['file']}: {error['error']}")
            st.rerun()
        except Exception as exc:
            st.error(f"Rebuild failed: {exc}")

elif screen == "Chat":
    st.header("Chat")
    controls = st.columns([1, 1])
    if controls[0].button("New conversation"):
        st.session_state.conversation_id = str(uuid.uuid4())
        st.rerun()
    if controls[1].button("Clear conversation"):
        st.session_state.memory.clear(st.session_state.conversation_id)
        st.session_state.latest_state = None
        st.rerun()
    st.caption(f"Conversation: {st.session_state.conversation_id}")

    memory = st.session_state.memory.get(st.session_state.conversation_id)
    for message in memory.get_messages():
        with st.chat_message(message.role):
            st.markdown(message.content)

    question = st.chat_input("Ask a question")
    if question:
        memory.add_message(ConversationMessage("user", question))
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Running the agent workflow..."):
                try:
                    model = get_embedding_model(model_name)
                    supervisor = build_supervisor(store, model)
                    state = AgentState(question=question, messages=memory.get_messages())
                    state = supervisor.run(state)
                    st.session_state.latest_state = state
                    answer = state.answer or "The system could not produce an answer."
                    st.markdown(answer)
                    memory.add_message(ConversationMessage("assistant", answer))
                except Exception as exc:
                    st.error(f"The workflow failed: {exc}")

elif screen == "Sources":
    st.header("Sources used in the latest answer")
    state = st.session_state.latest_state
    if state is None:
        st.info("Ask a question in Chat first.")
    elif not state.accepted_evidence:
        st.info("No accepted evidence was used.")
    else:
        for result in state.accepted_evidence:
            chunk = result.chunk
            name = chunk.source_name or chunk.document_id
            page = f"Page {chunk.page_number}" if chunk.page_number is not None else "Page unavailable"
            with st.expander(f"{name} - {page} - {chunk.id}"):
                st.write(f"Document ID: `{chunk.document_id}`")
                st.write(f"Retrieval score: `{result.score:.4f}`")
                st.write(chunk.text)

elif screen == "Agent Activity":
    st.header("Agent execution timeline")
    state = st.session_state.latest_state
    if state is None:
        st.info("No agent activity yet.")
    else:
        for event in state.events:
            label = "passed" if event.success else "failed"
            with st.expander(f"{event.agent_name} - {label} - {event.duration_ms:.1f} ms"):
                st.write(f"Action: {event.route_or_action}")
                st.write(f"Decision: {event.decision_summary}")
                if event.error_message:
                    st.error(event.error_message)
        if state.errors:
            st.subheader("Errors")
            for error in state.errors:
                st.write(error)

elif screen == "Retrieval Settings":
    st.header("Retrieval settings")
    settings = get_settings()
    top_k = st.number_input("Top-K", min_value=1, max_value=50, value=settings["top_k"])
    mode = st.selectbox("Retrieval mode", ["Semantic", "Keyword", "Hybrid"],
                        index=["Semantic", "Keyword", "Hybrid"].index(settings["mode"]))
    chunk_size = st.number_input("Chunk size", min_value=100, max_value=5000,
                                 value=settings["chunk_size"])
    chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=4999,
                                    value=settings["chunk_overlap"])
    if chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")
    if st.button("Save settings"):
        if chunk_overlap >= chunk_size:
            st.error("Settings were not saved.")
        else:
            st.session_state.retrieval_settings = {
                "top_k": int(top_k),
                "mode": mode,
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
            }
            st.success("Settings saved. Rebuild the index to apply new chunk size or overlap.")
    st.warning("Changing chunk size or overlap requires rebuilding the index.")

elif screen == "Evaluation":
    st.header("Evaluation")
    dataset_path = ROOT / "data" / "evaluation_questions.json"
    st.write(f"Test dataset: `{dataset_path.name}`")
    if dataset_path.exists():
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        st.metric("Test questions", len(data))
    else:
        data = []
        st.warning("No evaluation dataset found.")
    if st.button("Run evaluation", type="primary"):
        if not data:
            st.warning("The evaluation dataset is unavailable.")
        else:
            llm = LLMClient()
            model = get_embedding_model(model_name)
            settings = get_settings()

            def direct(question: str) -> dict:
                if not llm.is_configured():
                    return {"answer": "General model answer unavailable: LLM_API_KEY is not configured.", "citations": []}
                try:
                    answer = llm.chat([
                        {"role": "system", "content": "Answer directly as general model knowledge."},
                        {"role": "user", "content": question},
                    ])
                    return {"answer": "General model answer:\n\n" + answer, "citations": [], "agent_calls": 0, "retrieval_rounds": 0}
                except Exception as exc:
                    return {"answer": f"Direct LLM error: {exc}", "citations": [], "agent_calls": 0, "retrieval_rounds": 0}

            def traditional(question: str) -> dict:
                from rag.retrieval import semantic_search, keyword_search, hybrid_search
                embedding = model.embed_query(question)
                if settings["mode"] == "Semantic":
                    evidence = semantic_search(embedding, store, settings["top_k"])
                elif settings["mode"] == "Keyword":
                    evidence = keyword_search(question, store, settings["top_k"])
                else:
                    evidence = hybrid_search(question, embedding, store, settings["top_k"])
                context = "\n\n".join(item.chunk.text for item in evidence)
                citations = [
                    f"[Source: {item.chunk.source_name or item.chunk.document_id}, "
                    f"{'Page ' + str(item.chunk.page_number) if item.chunk.page_number is not None else 'Page unavailable'}, "
                    f"Chunk: {item.chunk.id}]"
                    for item in evidence
                ]
                if not evidence:
                    answer = "Insufficient evidence in the uploaded documents."
                elif llm.is_configured():
                    try:
                        answer = llm.chat([
                            {"role": "system", "content": "Answer only from the context and cite chunk IDs. If insufficient, abstain."},
                            {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
                        ])
                    except Exception as exc:
                        answer = f"Traditional RAG error: {exc}"
                else:
                    answer = "Document-grounded context: " + context[:1500]
                return {"answer": answer, "citations": citations, "agent_calls": 2, "retrieval_rounds": 1}

            def agentic(question: str) -> dict:
                supervisor = build_supervisor(store, model)
                memory = st.session_state.memory.get(st.session_state.conversation_id)
                state = supervisor.run(AgentState(question=question, messages=memory.get_messages()))
                citations = [f"Chunk: {item.chunk.id}" for item in state.accepted_evidence]
                return {
                    "answer": state.answer or "Insufficient evidence.",
                    "citations": citations,
                    "agent_calls": len(state.events),
                    "retrieval_rounds": state.retrieval_attempts,
                }

            evaluation_results = run_evaluation(data, direct, traditional, agentic)
            st.session_state.evaluation_results = evaluation_results
            import pandas as pd
            summary = {}
            for mode in ("Direct LLM", "Traditional RAG", "Agentic RAG"):
                mode_rows = [row for row in evaluation_results if row.mode == mode]
                summary[mode] = {
                    "Average correctness": sum(row.correctness for row in mode_rows) / len(mode_rows),
                    "Average faithfulness": sum(row.faithfulness for row in mode_rows) / len(mode_rows),
                    "Average latency ms": sum(row.latency_ms for row in mode_rows) / len(mode_rows),
                    "Average agent calls": sum(row.agent_calls for row in mode_rows) / len(mode_rows),
                }
            st.subheader("Metric comparison")
            st.dataframe(pd.DataFrame(summary).T)
            st.subheader("Example answers")
            for row in evaluation_results[:10]:
                with st.expander(f"{row.mode}: {row.question[:80]}"):
                    st.write("Answer:", row.answer)
                    st.write("Expected:", row.expected_answer)
                    st.write("Citations valid:", row.citations_valid)
        if "evaluation_results" in st.session_state:
            import pandas as pd
            export_rows = [
                {
                    "mode": row.mode,
                    "question": row.question,
                    "answer": row.answer,
                    "expected_answer": row.expected_answer,
                    "latency_ms": row.latency_ms,
                    "agent_calls": row.agent_calls,
                    "retrieval_rounds": row.retrieval_rounds,
                    "correctness": row.correctness,
                    "faithfulness": row.faithfulness,
                    "citations_valid": row.citations_valid,
                }
                for row in st.session_state.evaluation_results
            ]
            st.download_button(
                "Export evaluation results",
                data=pd.DataFrame(export_rows).to_csv(index=False),
                file_name="evaluation_results.csv",
                mime="text/csv",
            )