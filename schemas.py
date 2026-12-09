"""Shared records for documents, agents, retrieval, and evaluation."""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


@dataclass
class Document:
    """A parsed source document and its path."""

    id: str
    source_path: Path
    text: str
    pages: dict[int, str] = field(default_factory=dict)


@dataclass
class Chunk:
    """A passage with its source document and optional PDF page number."""

    id: str
    document_id: str
    text: str
    page_number: int | None = None
    source_name: str | None = None


@dataclass
class RetrievedChunk:
    """A chunk paired with its score for the current query."""

    chunk: Chunk
    score: float


@dataclass
class ConversationMessage:
    """A message in a single conversation session."""

    role: Literal["user", "assistant", "system"]
    content: str


@dataclass
class Citation:
    document_name: str
    document_id: str
    page_number: int | None
    chunk_id: str
    text: str

    def render(self) -> str:
        page = f", Page {self.page_number}" if self.page_number is not None else ""
        return f"[Source: {self.document_name}{page}, Chunk: {self.chunk_id}]"


@dataclass
class RetrievalPlan:
    subquestions: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    mode: str = "hybrid"
    top_k: int = 5


@dataclass
class GradingResult:
    sufficient: bool
    accepted_chunks: list[RetrievedChunk] = field(default_factory=list)
    rejected_chunks: list[RetrievedChunk] = field(default_factory=list)
    covered_subquestions: list[str] = field(default_factory=list)
    missing_subquestions: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class VerificationResult:
    outcome: Literal["pass", "revise", "retrieve_more"]
    reason: str
    invalid_citations: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)


@dataclass
class AgentExecutionEvent:
    agent_name: str
    start_time: str
    end_time: str
    duration_ms: float
    route_or_action: str
    decision_summary: str
    success: bool
    error_message: str | None = None

    @classmethod
    def create(cls, agent_name: str, route_or_action: str, decision_summary: str,
               success: bool = True, error_message: str | None = None,
               start_time: datetime | None = None) -> "AgentExecutionEvent":
        started = start_time or datetime.now()
        ended = datetime.now()
        return cls(
            agent_name=agent_name,
            start_time=started.isoformat(timespec="milliseconds"),
            end_time=ended.isoformat(timespec="milliseconds"),
            duration_ms=round((ended - started).total_seconds() * 1000, 3),
            route_or_action=route_or_action,
            decision_summary=decision_summary,
            success=success,
            error_message=error_message,
        )


@dataclass
class FinalAnswer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = False
    sufficient_evidence: bool = True
    sources: list[RetrievedChunk] = field(default_factory=list)


@dataclass
class EvaluationResult:
    mode: str
    question: str
    answer: str
    expected_answer: str
    latency_ms: float
    agent_calls: int
    retrieval_rounds: int
    token_usage: int | None
    correctness: float
    faithfulness: float
    citations_valid: bool


class RouterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: Literal["general", "knowledge_based", "clarification"]
    summary: str = Field(min_length=1)


class GraderOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sufficient: bool
    covered_subquestions: list[str] = Field(default_factory=list)
    missing_subquestions: list[str] = Field(default_factory=list)
    reason: str
