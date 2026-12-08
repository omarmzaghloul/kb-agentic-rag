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
| `requirements.txt` and `.env.example` | Reserve the dependency list and show suggested environment settings for future implementation. |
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

The scaffold uses Python 3.10 or later and standard-library imports. It contains
data records, class and function signatures, and TODOs. The entry point and
dependency list are empty. Agent execution,
retrieval, storage operations, and tool execution are planned. Individual agents
can use their own models, providers, APIs, and inference libraries. Dependencies
will be selected as the components are implemented.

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
