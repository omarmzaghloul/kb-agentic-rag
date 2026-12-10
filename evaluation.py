"""Compare recorded answers or exercise the three pipelines with an offline model."""

import json
import re
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from agents.state import AgentState
from agents.supervisor import prepare_evidence
from schemas import CITATION, ConversationMessage


APPROACHES = ("Direct LLM", "Traditional RAG", "Agentic RAG")
DATASET = Path(__file__).parent / "data" / "evaluation_questions.json"
STOP_WORDS = set("a an the of to and or for is are in it its on by from at as with be".split())


def load_cases(path=DATASET):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def _score(case, run, model):
    answer = run["answer"]
    status = run["status"]
    if not isinstance(answer, str) or status not in {
        "answered", "clarification", "insufficient_evidence", "failed"
    }:
        raise ValueError("Each run needs an answer string and a terminal status")

    answer_text = CITATION.sub("", answer)
    words = _words(answer_text)
    correctness = float(bool(answer.strip()) and status == case["expected_status"])
    if correctness and status == "answered":
        normalized = " " + " ".join(words) + " "
        groups = case["concepts"]
        hits = sum(any(" " + " ".join(_words(term)) + " " in normalized for term in group)
                   for group in groups)
        correctness = hits / len(groups)

    direct = run["approach"] == "Direct LLM"
    faithfulness = citation_validity = None
    if not direct and status == "answered":
        evidence = run.get("evidence", {})
        if not isinstance(evidence, dict) or not all(isinstance(text, str) for text in evidence.values()):
            raise ValueError("Evidence must map chunk IDs to source text")
        citations = CITATION.findall(answer)
        valid = [cid for cid in citations if re.fullmatch(r"C[1-9]\d*", cid) and cid in evidence]
        citation_validity = len(valid) / len(citations) if citations else 0.0
        supported = set(_words(" ".join(evidence[cid] for cid in valid)))
        content = set(words) - STOP_WORDS
        faithfulness = len(content & supported) / len(content) if content else 0.0

    passed = correctness == 1 and citation_validity in (None, 1) and (
        faithfulness is None or faithfulness >= 0.5
    )
    return {
        "id": case["id"], "category": case["category"], "question": case["question"],
        "reference": case["reference"], "approach": run["approach"], "model": model,
        "status": status, "answer": answer, "correctness": correctness, "faithfulness": faithfulness,
        "citation_validity": citation_validity, "latency_ms": run.get("latency_ms"),
        "agent_calls": run.get("agent_calls"), "token_usage": run.get("token_usage"),
        "retrieval_rounds": None if direct else run.get("retrieval_rounds"),
        "passed": passed, "errors": run.get("errors", []),
    }


def score_recordings(recording, cases):
    """Score complete three-way comparisons for any subset of the benchmark."""
    if not isinstance(recording, dict) or not isinstance(recording.get("model"), str) or not recording["model"].strip():
        raise ValueError("Supply the shared answer-generation model in the recording")
    runs = recording.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Supply a nonempty list of recorded runs")
    model = recording["model"]
    by_id = {case["id"]: case for case in cases}
    seen = set()
    rows = []
    for run in runs:
        case_id, approach = run["id"], run["approach"]
        if case_id not in by_id or approach not in APPROACHES or (case_id, approach) in seen:
            raise ValueError(f"Unknown or duplicate case/approach: {case_id}, {approach}")
        if run.get("model", model) != model or run.get("question", by_id[case_id]["question"]) != by_id[case_id]["question"]:
            raise ValueError(f"Model or question differs from the comparison for {case_id}")
        for metric in ("latency_ms", "agent_calls", "retrieval_rounds", "token_usage"):
            value = run.get(metric)
            if value is not None and (not isinstance(value, (int, float)) or value < 0):
                raise ValueError(f"Expected a nonnegative number or null for {metric}")
        seen.add((case_id, approach))
        rows.append(_score(by_id[case_id], run, model))
    if len(seen) != len({case_id for case_id, _ in seen}) * len(APPROACHES):
        raise ValueError("Include all three approaches for every selected case")
    return rows


def run_evaluation(llm, supervisor, retriever, cases, *, top_k=3, retrieval_mode="hybrid", context_budget=8000):
    """Compare the same questions and histories using an explicitly offline answer model."""
    if getattr(llm, "offline", False) is not True:
        raise ValueError("Evaluation requires an offline model or recorded responses")
    if any(getattr(agent, "llm", llm) is not llm for agent in supervisor.agents.values()):
        raise ValueError("All agents in the evaluation must share the supplied offline model")

    rows = []
    for case in cases:
        for approach in APPROACHES:
            state = AgentState(
                question=case["question"],
                messages=[ConversationMessage(**message) for message in case.get("history", [])],
                top_k=top_k, retrieval_mode=retrieval_mode, context_budget=context_budget,
            )
            started = perf_counter()
            tokens_before = getattr(llm, "total_tokens", None)
            agent_calls = 0
            try:
                if approach == "Agentic RAG":
                    supervisor.run(state)
                else:
                    if approach == "Traditional RAG":
                        state.retrieval_attempts = 1
                        agent_calls = 1
                        retriever.run(state)
                        if state.errors:
                            raise ValueError(state.errors[-1])
                        state.accepted_evidence = prepare_evidence(state.retrieved_chunks, context_budget)
                    instruction = (
                        "Answer the question using the history. Ask for clarification if ambiguous. "
                        "Return a JSON object with answer and status "
                        "(answered, clarification or insufficient_evidence). "
                    )
                    if approach == "Traditional RAG":
                        instruction += "Use only the provided evidence and cite [C1] style IDs. Abstain if evidence is insufficient."
                    response = llm.ask(instruction, {
                        "question": state.question, "history": [asdict(msg) for msg in state.messages],
                        "evidence": [chunk.chunk for chunk in state.accepted_evidence],
                    })
                    state.answer, state.status = response["answer"], response["status"]
                    if not isinstance(state.answer, str) or state.status not in ("answered", "clarification", "insufficient_evidence"):
                        raise ValueError("Invalid answer or status")
            except Exception as error:
                state.answer, state.status = "", "failed"
                state.errors.append(str(error))
            elapsed = (perf_counter() - started) * 1000
            tokens_after = getattr(llm, "total_tokens", None)
            tokens = tokens_after - tokens_before if None not in (tokens_before, tokens_after) else None
            rows.append(_score(case, {
                "approach": approach, "status": state.status, "answer": state.answer or "",
                "evidence": {item.chunk["chunk_id"]: item.chunk["text"] for item in state.accepted_evidence},
                "agent_calls": len(state.events) if approach == "Agentic RAG" else agent_calls,
                "retrieval_rounds": state.retrieval_attempts, "token_usage": tokens,
                "latency_ms": round(elapsed, 2), "errors": state.errors,
            }, getattr(llm, "model", type(llm).__name__)))
    return rows


if __name__ == "__main__":
    import sys

    recording = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(score_recordings(recording, load_cases()), ensure_ascii=False, indent=2))
