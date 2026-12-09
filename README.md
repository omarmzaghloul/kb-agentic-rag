# Academic Agentic RAG

This Python project is a scaffold for an academic retrieval-augmented generation
(RAG) system. The goal is to answer questions about a local collection of PDF and
TXT documents, cite the passages behind each answer, and verify that the evidence
covers the question. It uses a modular monolith with agent coordination, local
indexing, and the planned user interface in one project.

## Project structure

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── schemas.py
├── memory.py
├── tools.py
├── agents/
│   ├── __init__.py
│   ├── base.py
│   ├── state.py
│   ├── supervisor.py
│   ├── router.py
│   ├── planner.py
│   ├── rewriter.py
│   ├── retriever.py
│   ├── reranker.py
│   ├── grader.py
│   ├── generator.py
│   └── verifier.py
├── rag/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── parsing.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── storage.py
│   └── retrieval.py
├── ui/
│   └── .gitkeep
└── data/
    ├── documents/
    │   └── .gitkeep
    └── index/
        └── .gitkeep
```

| File or package | Responsibility |
| --- | --- |
| `agents/base.py` and `agents/state.py` | Define the common `run(state)` interface and carry question, evidence, answer, and execution state through the workflow. |
| `rag/parsing.py` | Defines the interface for parsing PDF and TXT documents into `Document` records. |
| `rag/ingestion.py`, `rag/chunking.py`, and `rag/embeddings.py` | Define the interfaces for indexing documents, splitting overlapping passages, and embedding both passages and queries with the same model. |
| `rag/storage.py` and `rag/retrieval.py` | Define the local vector store and the interfaces for cosine similarity, semantic search, keyword search, hybrid search, and Top-K ranking. |
| `schemas.py` | Defines records for documents, chunks, scored results, and conversation messages. |
| `memory.py` | Defines the history interface for a single conversation session. |
| `tools.py` | Defines the callable tool registry and the shape of success and error responses. |
| `app.py` and `ui/` | Reserve the entry point and modules for the planned Streamlit interface. |
| `requirements.txt` and `.env.example` | List dependencies and show example environment settings. |
| `.gitignore` and `data/` | Keep local settings, uploaded documents, and generated indexes out of version control while tracking the directory placeholders. |

## Agents

| Agent | Planned responsibility |
| --- | --- |
| Supervisor | Manages shared state, selects workflow steps, enforces retrieval and answer revision limits, and records failures and execution events. |
| Router | Determines whether a question is general, knowledge-based, or needs clarification. |
| Planner | Identifies complex questions and decomposes them into subquestions. |
| Rewriter | Resolves follow-up references and reformulates questions into standalone retrieval queries. |
| Retriever | Calls retrieval tools and returns ranked chunks. |
| Reranker | Reorders retrieved chunks by relevance to the question. |
| Grader | Checks evidence relevance, sufficiency, and coverage. |
| Generator | Drafts an answer from accepted evidence and cites its sources. |
| Verifier | Checks answer claims against their citations and verifies completeness. |

## Intended stack and development status

The project uses Python 3.10 or later. Document chunks and queries are embedded
locally with Sentence Transformers. The first use of a model from Hugging Face
downloads its files if they are missing from the local cache. The entry point,
agent execution, storage operations, and tool execution are planned.

Configuration will come from environment variables and a local `.env` file.
Streamlit is planned for the GUI. GUI implementation, evaluation, and testing
will be added in later development stages.

## Planned local storage

Original PDF and TXT files will live in `data/documents/`. The index will be
written to `data/index/` using three files.

| Index file | Contents |
| --- | --- |
| `documents.json` | Source document metadata, such as the document ID and path. |
| `chunks.json` | Chunk text and source metadata, including the document ID and PDF page when available. |
| `embeddings.npy` | A NumPy embedding matrix. Each row corresponds to the chunk at the same position in `chunks.json`. |

Indexing will normalize embeddings before writing them. The application will
load the index into memory at runtime, and retrieval will operate on that
in-memory data. Conversation history will be maintained separately for each
session. The data directories currently contain only their `.gitkeep` files.

## Implementation overview

Agentic RAG uses nine small agents coordinated by an explicit supervisor state
machine. Retrieval is conditional rather than a fixed pipeline:

```text
Question -> Router
   |-- general -> Generator -> Verifier
   |-- clarification -> clarification response
   `-- knowledge-based -> Planner -> Rewriter -> Retriever -> Reranker -> Grader
                            |              (insufficient evidence)
                            `---------- Rewriter -> Retriever -> Reranker -> Grader
                         Sufficient -> Generator -> Verifier
                         Verification revise/retrieve_more -> bounded recovery loop
```

### Agents

- Supervisor: owns the workflow, execution events, retry limits, and revision limits.
- Router: selects general, knowledge-based, or clarification.
- Planner: decomposes complex questions into subquestions.
- Rewriter: creates standalone and alternative retrieval queries.
- Retriever: executes semantic, BM25 keyword, or Reciprocal Rank Fusion hybrid retrieval.
- Reranker: locally deduplicates and scores candidates by lexical relevance.
- Grader: checks chunk relevance and subquestion coverage.
- Generator: produces labeled general answers or evidence-grounded answers with citations.
- Verifier: validates citation chunk IDs and evidence coverage, with pass/revise/retrieve-more outcomes.

### RAG infrastructure

PDF pages are extracted with `pypdf`, with Docling retained as a parser fallback.
TXT files are normalized and indexed as text. Chunk IDs include the document ID,
and PDF chunks retain their source page. The local index consists of
`documents.json`, `chunks.json`, and `embeddings.npy`. Hybrid retrieval uses
Reciprocal Rank Fusion:

```text
RRF(d) = sum(1 / (60 + rank(d)))
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `LLM_API_KEY` in `.env`. Configure `LLM_MODEL` and `LLM_BASE_URL` for an
OpenAI-compatible API. `EMBEDDING_MODEL` defaults to
`sentence-transformers/all-MiniLM-L6-v2`.

## Run

```powershell
streamlit run app.py
```

Upload PDF/TXT documents on the Knowledge Base screen, then index them. Use Chat
for follow-up conversations. Sources and Agent Activity show real backend
evidence and execution events.

## Evaluation

The 22-case dataset is stored at `data/evaluation_questions.json`. The Evaluation
screen runs Direct LLM, Traditional RAG, and Agentic RAG over the same questions
and exports the results as CSV. API-key and network requirements are reported
rather than fabricated.

## Tests

```powershell
python -m pytest -q
```

Tests cover RAG primitives, storage, memory, tools, routing, grading, reranking,
citations, and general-answer behavior without requiring an API key.

## Technologies

Python 3.10+, Streamlit, NumPy, Sentence Transformers, Pydantic, pypdf, Docling,
Pytest, JSON, and NumPy persistence. The project does not use LangChain,
LangGraph, CrewAI, AutoGen, or LlamaIndex.
