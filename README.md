# Academic Agentic RAG

A Streamlit app for asking questions about a collection of educational PDFs. Document answers link to source passages with citations such as `[C1]`. The project includes 20 PDFs, a nine-agent workflow and an offline comparison benchmark.

## Run the app

From the project root, use Python 3.10 or later. These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Keep your existing `.env` when one is present. Set `GEMINI_API_KEY` for interactive chat. `GEMINI_MODEL` selects the shared answer model and defaults to `gemini-flash-latest`. `EMBEDDING_MODEL` and `CROSS_ENCODER_MODEL` select the local embedding and reranking models. Their example settings are `BAAI/bge-m3` and `cross-encoder/ms-marco-MiniLM-L-6-v2`. First use of an uncached local model requires downloading its weights. Chat sends the question, relevant history and selected passages to Gemini. Opening the app and indexing PDFs do not invoke Gemini. [Gemini model names](https://ai.google.dev/gemini-api/docs/models)

1. Open **Knowledge Base**. Select a bundled PDF or add an upload, then click **Index / reindex selected** or **Index all PDFs**. Inspect the extracted chunks, counts and indexing status here.
2. In **Retrieval Settings**, choose keyword, semantic or hybrid search, Top K per query, and the maximum number of evidence-text characters passed downstream.
3. In **Chat**, ask a question. For the electricity and circuits sample, try *What does a voltmeter measure?* Use the conversation selector for separate histories and **Clear history** to reset the active conversation.
4. Open **Sources** for cited excerpts and page numbers. **Agent Activity** shows decisions, timings, retrieval rounds, revisions and errors for a selected turn.

The entry point wires the models, registry and agents. Each Streamlit session has one in-memory vector store shared by ingestion and retrieval, including across its conversations. Reindexing replaces the rows for that source. Removing a bundled document clears its index rows and preserves the original PDF. Uploaded PDFs use a session-specific temporary directory. The index and conversation memory last for the session.

## Agent workflow

| Agent | Responsibility |
| --- | --- |
| Supervisor | Runs the conditional workflow, records step durations and decisions, and enforces retry limits. |
| Router | Chooses clarification, general assistance or document retrieval. Flags questions that need planning or rewriting. |
| Planner | Splits a complex request into independently searchable subquestions. |
| Rewriter | Uses history, earlier queries and evidence gaps to produce fresh standalone queries. |
| Retriever | Calls registered keyword, semantic or hybrid search against the shared store. |
| Reranker | Scores the candidates with the configured cross-encoder. |
| Grader | Selects evidence, maps subquestions to supporting passages and identifies gaps. |
| Generator | Drafts an answer with inline chunk IDs, or labels general answers as not document-grounded. Revises drafts using verifier feedback. |
| Verifier | Checks citation IDs, grounding and completeness, then accepts, requests a revision or asks for more evidence. |

Clarification ends the turn immediately. General questions proceed to generation and verification. Document questions take the retrieval path with planning and rewriting when needed. Further searches retain earlier candidates. Before grading, the supervisor deduplicates ranked passages, clips evidence to the character budget and assigns local citation IDs on copies. The PDF index keeps its original chunk dictionaries. Defaults allow three retrieval rounds in total and one answer revision per turn. Exhausting a limit returns an explicit insufficiency or failure message.

The existing PDF parser and chunker support numbered questions with their answers. Free-form documents, TXT ingestion, and user-selected chunk size or overlap are postponed because they require changes to that pipeline. The app shows the active chunking policy. Index storage is in RAM.

## Offline tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q test
```

The nine short tests cover one agent each using local fixtures and fake model outputs. The tests require neither credentials nor model downloads.

## Evaluation

`data/evaluation_questions.json` contains 23 cases covering single-document answers, multi-document synthesis, follow-ups with supplied history, ambiguous requests and information missing from the collection. Each has a reference answer or expected outcome. Source references in the dataset use `filename.pdf#question_number`.

`evaluation.run_evaluation` exercises three approaches with the same cases, histories and offline answer model. Direct LLM answers the question directly. Traditional RAG performs one retrieval round before generation. Agentic RAG uses the supervisor. The function accepts a replay or test model with `offline = True` and requires the agents to share it. Test-double outputs are for checking the pipeline and do not measure Gemini quality.

**Evaluation** in the GUI scores existing recorded answers locally. Upload a JSON object containing a shared `model` name and a `runs` list. Include one run for each of `Direct LLM`, `Traditional RAG` and `Agentic RAG` for each selected case. Each run supplies:

- `id` from the dataset, `approach`, the verbatim `answer`, and `status` (`answered`, `clarification`, `insufficient_evidence` or `failed`).
- For grounded answers, `evidence` mapping each available citation ID to its passage text.
- Recorded `latency_ms`, `agent_calls`, `retrieval_rounds` and `token_usage` when available. Omit unavailable measurements or use JSON null.

The GUI shows mean scores by approach, the recorded answers alongside their references and a failed-cases filter. A local file can also be scored from the command line.

```powershell
.\.venv\Scripts\python.exe evaluation.py recorded_comparison.json
```

| Metric | Definition |
| --- | --- |
| Answer correctness | For answerable cases, fraction of reference concepts matched by a listed phrase or synonym. For clarification and abstention, checks the expected status and a nonempty response. |
| Faithfulness | Fraction of unique answer content words present in cited passages. A lexical proxy for support. |
| Citation validity | Fraction of cited IDs present in the supplied evidence map. An answered grounded case with no citations scores zero. |
| Response latency | Elapsed milliseconds for the approach or the latency supplied with a recording. Offline replay timing describes local execution. |
| Agent calls | Number of executed agent steps. Direct generation uses zero and the traditional baseline calls the retriever once. |
| Retrieval rounds | Number of retrieval passes, including retries. |
| Token usage | Model-reported total token difference for the run or the value supplied with a recording. Unavailable counts display as N/A. |

For direct LLM, faithfulness to retrieved passages, citation validity and retrieval rounds are N/A. Non-answer outcomes have no grounded-answer scores. A case passes with full correctness, valid citations when applicable and at least 0.5 lexical faithfulness when applicable. These automated checks can miss paraphrases and do not establish factual entailment. The repository includes reference cases; measured Gemini comparisons require genuine recordings.
