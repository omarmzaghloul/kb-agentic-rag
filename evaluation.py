"""Deterministic framework for comparing Direct, Traditional RAG, and Agentic RAG modes."""

import json
import time
from pathlib import Path

from schemas import EvaluationResult


def load_test_dataset(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a JSON list")
    return data


def _answer_correctness(answer: str, expected: str) -> float:
    answer_lower = answer.lower()
    expected_lower = expected.lower()
    if not expected_lower:
        return 1.0 if "insufficient evidence" in answer_lower else 0.0
    answer_terms = {term for term in expected_lower.replace(",", " ").split() if len(term) > 3}
    if not answer_terms:
        return 1.0 if expected_lower in answer_lower else 0.0
    overlap = sum(1 for term in answer_terms if term in answer_lower)
    return overlap / len(answer_terms)


def run_evaluation(test_cases: list[dict], direct_callable, rag_callable, agentic_callable) -> list[EvaluationResult]:
    """Run all three modes over the same cases and return comparable measurements."""
    results = []
    for case in test_cases:
        question = case["question"]
        expected = case.get("expected_answer", "")
        for mode, callable in (
            ("Direct LLM", direct_callable),
            ("Traditional RAG", rag_callable),
            ("Agentic RAG", agentic_callable),
        ):
            started = time.perf_counter()
            outcome = callable(question)
            elapsed = (time.perf_counter() - started) * 1000
            answer = outcome.get("answer", "") if isinstance(outcome, dict) else str(outcome)
            citations = outcome.get("citations", []) if isinstance(outcome, dict) else []
            agent_calls = outcome.get("agent_calls", 0) if isinstance(outcome, dict) else 0
            retrieval_rounds = outcome.get("retrieval_rounds", 0) if isinstance(outcome, dict) else 0
            valid_citations = all(isinstance(citation, str) for citation in citations)
            results.append(EvaluationResult(
                mode=mode,
                question=question,
                answer=answer,
                expected_answer=expected,
                latency_ms=round(elapsed, 3),
                agent_calls=agent_calls,
                retrieval_rounds=retrieval_rounds,
                token_usage=None,
                correctness=_answer_correctness(answer, expected),
                faithfulness=1.0 if (mode == "Direct LLM" or valid_citations) else 0.0,
                citations_valid=valid_citations,
            ))
    return results
