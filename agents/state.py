"""Shared state for processing one question."""

from dataclasses import dataclass, field
from typing import Literal

from schemas import ConversationMessage, RetrievedChunk


@dataclass
class AgentState:
    """Carry the question, intermediate results, and execution status."""

    question: str
    messages: list[ConversationMessage] = field(default_factory=list)
    route: Literal["general", "knowledge_based", "clarification"] | None = None
    subquestions: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    accepted_evidence: list[RetrievedChunk] = field(default_factory=list)
    evidence_sufficient: bool | None = None
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    answer_verified: bool | None = None
    retrieval_attempts: int = 0
    answer_revision_attempts: int = 0
    errors: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    top_k: int = 3
    retrieval_mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    context_budget: int = 8000  # characters of evidence text
    needs_planning: bool = False
    needs_rewrite: bool = False
    attempted_queries: list[str] = field(default_factory=list)
    coverage: dict[str, bool] = field(default_factory=dict)
    missing_information: list[str] = field(default_factory=list)
    verification: Literal["pass", "revise", "retrieve_more"] | None = None
    feedback: str = ""
    decision: str = ""
    status: str = "pending"
