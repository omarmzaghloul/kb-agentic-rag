"""Streamlit views for the in-memory knowledge base and conversations."""

import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import streamlit as st

from agents.state import AgentState
from memory import ConversationMemory
from rag.ingestion import index_document
from schemas import ConversationMessage


DOCUMENTS = Path(__file__).resolve().parents[1] / "data" / "documents"
VIEWS = ("Knowledge Base", "Chat", "Sources", "Agent Activity", "Retrieval Settings", "Evaluation")


def _knowledge_base(store, load_embedding):
    session = st.session_state
    if "documents" not in session:
        session.documents = {
            path: {"status": "Available", "chunks": []} for path in sorted(DOCUMENTS.glob("*.pdf"))
        }
        session.upload_directory = TemporaryDirectory()
    documents = session.documents
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add uploads", disabled=not uploads):
        for upload in uploads:
            path = Path(session.upload_directory.name) / Path(upload.name).name
            data = upload.getvalue()
            if path in documents and path.read_bytes() == data:
                continue
            path.write_bytes(data)
            store.add([], [], source_path=path)
            documents[path] = {"status": "Available", "chunks": []}
        st.success("Uploads are ready to index.")

    if not documents:
        st.info("Upload a PDF to start the knowledge base.")
        return

    selected = st.selectbox(
        "Document", list(documents),
        format_func=lambda p: f"{p.name} ({'sample' if p.parent == DOCUMENTS else 'upload'})",
    )
    first, second, third = st.columns(3)
    index_one = first.button("Index / reindex selected")
    index_all = second.button("Index all PDFs")
    if third.button("Remove selected"):
        store.add([], [], source_path=selected)
        if selected.parent == DOCUMENTS:
            documents[selected] = {"status": "Removed from index", "chunks": []}
        else:
            selected.unlink(missing_ok=True)
            del documents[selected]
        st.rerun()

    if index_one or index_all:
        with st.spinner("Indexing PDFs"):
            try:
                model = load_embedding()
            except Exception as error:
                st.error(str(error))
            else:
                for path in documents if index_all else [selected]:
                    try:
                        chunks = index_document(path, model, store)
                        documents[path] = {"status": "Indexed" if chunks else "No Q&A found", "chunks": chunks}
                    except Exception as error:
                        documents[path]["status"] = f"Indexing failed: {error}"

    st.write(f"{len(store.chunks)} chunks in the index")
    st.dataframe([
        {"Document": path.name, "Status": entry["status"], "Chunks": len(entry["chunks"])}
        for path, entry in documents.items()
    ], hide_index=True)
    with st.expander("Inspect selected PDF"):
        st.download_button("Download PDF", selected.read_bytes(), file_name=selected.name, mime="application/pdf")
        st.dataframe(documents[selected]["chunks"], hide_index=True)


def _new_conversation():
    session = st.session_state
    name = f"Conversation {len(session.memories) + 1}"
    session.memories[name] = ConversationMemory()
    session.turns[name] = []
    session.active_conversation = name


def _chat(load_supervisor, memory, turns):
    if st.button("Clear history"):
        memory.clear()
        turns.clear()
    for message in memory.get_messages():
        st.chat_message(message.role).write(message.content)
    question = st.chat_input("Ask a question")
    if question:
        st.chat_message("user").write(question)
        state = AgentState(question=question, messages=memory.get_messages(), **st.session_state.settings)
        with st.spinner("Answering"):
            try:
                state = load_supervisor().run(state)
            except Exception as error:
                state.status = "failed"
                state.errors.append(str(error))
                state.answer = "The question could not be answered. See Agent Activity for details."
        memory.add_message(ConversationMessage("user", question))
        memory.add_message(ConversationMessage("assistant", state.answer or "No answer was returned."))
        turns.append(state)
        st.rerun()


def _inspect_turn(view, turns):
    if not turns:
        st.info("Ask a question in Chat to inspect its sources and activity.")
        return
    index = st.selectbox(
        "Question", list(reversed(range(len(turns)))),
        format_func=lambda i: f"{i + 1}. {turns[i].question}",
    )
    state = turns[index]
    if view == "Sources":
        sources = {item.chunk["chunk_id"]: item.chunk for item in state.accepted_evidence}
        if not state.citations:
            st.info("This answer has no document citations.")
        for citation in dict.fromkeys(state.citations):
            chunk = sources.get(citation)
            if chunk:
                st.subheader(f"[{citation}] {chunk['document_name']} · page {chunk['page_number']}")
                st.write(chunk["text"])
    else:
        st.write(f"Status: {state.status} · Retrieval rounds: {state.retrieval_attempts} · "
                 f"Answer revisions: {state.answer_revision_attempts}")
        st.dataframe(state.events, hide_index=True)
        for error in state.errors:
            st.error(error)


def _settings():
    settings = st.session_state.settings
    modes = ("semantic", "keyword", "hybrid")
    with st.form("retrieval_settings"):
        top_k = st.number_input("Top K per query", 1, value=settings["top_k"])
        mode = st.selectbox("Retrieval mode", modes, index=modes.index(settings["retrieval_mode"]))
        budget = st.number_input("Evidence budget (characters)", 1, value=settings["context_budget"])
        if st.form_submit_button("Apply settings"):
            st.session_state.settings = dict(top_k=top_k, retrieval_mode=mode, context_budget=budget)
            st.success("Settings saved for the next question.")
    st.caption("The PDF chunker keeps each numbered question and its answer together. "
               "Chunk size and overlap are fixed by these boundaries.")


def _evaluation():
    from evaluation import load_cases, score_recordings

    cases = load_cases()
    with st.expander(f"Evaluation questions ({len(cases)})"):
        st.dataframe([
            {key: case[key] for key in ("id", "category", "question", "reference")} for case in cases
        ], hide_index=True)
    upload = st.file_uploader("Load a recorded comparison (JSON)", type="json")
    if upload is None:
        st.info("Upload recorded outputs from the three approaches to compare them offline.")
        return
    try:
        rows = score_recordings(json.loads(upload.getvalue()), cases)
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"Could not read comparison: {error}")
        return
    metrics = ("correctness", "faithfulness", "citation_validity", "latency_ms",
               "agent_calls", "retrieval_rounds", "token_usage")
    summary = []
    for approach in dict.fromkeys(row["approach"] for row in rows):
        group = [row for row in rows if row["approach"] == approach]
        averages = {"Approach": approach, "Cases": len(group)}
        for metric in metrics:
            values = [row[metric] for row in group if row[metric] is not None]
            averages[metric] = f"{mean(values):.2f}" if values else "N/A"
        summary.append(averages)
    st.subheader("Mean scores by approach")
    st.dataframe(summary, hide_index=True)
    st.subheader("Recorded answers")
    failed_only = st.checkbox("Failed cases only")
    displayed = [row for row in rows if not failed_only or not row["passed"]]
    if displayed:
        st.dataframe(displayed, hide_index=True)
    else:
        st.info("No failed cases in this comparison.")


def render(store, load_embedding, load_supervisor):
    """Render one view. Load the models when a user starts indexing or asks a question."""
    session = st.session_state
    if "memories" not in session:
        session.memories = {}
        session.turns = {}
        _new_conversation()
        session.settings = dict(top_k=3, retrieval_mode="hybrid", context_budget=8000)
    view = st.sidebar.radio("View", VIEWS)
    st.sidebar.selectbox("Conversation", list(session.memories), key="active_conversation")
    st.sidebar.button("New conversation", on_click=_new_conversation)
    name = session.active_conversation
    st.title(view)
    if view == "Knowledge Base":
        _knowledge_base(store, load_embedding)
    elif view == "Chat":
        _chat(load_supervisor, session.memories[name], session.turns[name])
    elif view in ("Sources", "Agent Activity"):
        _inspect_turn(view, session.turns[name])
    elif view == "Retrieval Settings":
        _settings()
    else:
        _evaluation()
