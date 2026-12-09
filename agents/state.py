"""Shared state for processing one question."""

from dataclasses import dataclass, field
from typing import Literal

from schemas import (AgentExecutionEvent, ConversationMessage, RetrievedChunk,
                     GradingResult, VerificationResult)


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
    events: list[AgentExecutionEvent] = field(default_factory=list)
    event_summaries: list[str] = field(default_factory=list)
    grading: GradingResult | None = None
    verification: VerificationResult | None = None
    latest_decision: str = ""
    grounded: bool = False
