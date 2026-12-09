"""Answer drafting and citation selection."""

from agents.base import BaseAgent
from agents.state import AgentState


class GeneratorAgent(BaseAgent):
    """Draft answers from accepted evidence with source citations."""

    def __init__(self, llm=None) -> None:
        self.llm = llm

    def run(self, state: AgentState) -> AgentState:
        if state.route == "general":
            state.grounded = False
            prompt = "Answer clearly and concisely. This is general knowledge and is not grounded in uploaded documents."
            if self.llm and self.llm.is_configured():
                try:
                    state.answer = "General knowledge answer — not grounded in the uploaded documents.\n\n" + self.llm.chat([
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": state.question},
                    ])
                except Exception as exc:
                    state.errors.append(str(exc))
                    state.answer = "General knowledge answer — not grounded in the uploaded documents.\n\nI cannot produce this answer because the LLM is unavailable."
            else:
                state.answer = "General knowledge answer — not grounded in the uploaded documents.\n\nThe LLM API key is not configured."
            state.citations = []
            state.latest_decision = "Generated a clearly labeled general-knowledge answer."
            return state

        evidence = state.accepted_evidence
        if not evidence:
            state.answer = "Insufficient evidence in the uploaded documents to answer this question reliably."
            state.citations = []
            state.grounded = False
            state.latest_decision = "Abstained because no accepted evidence was available."
            return state

        context = "\n\n".join(
            f"[{source.chunk.id}] {source.chunk.text}"
            for source in evidence
        )
        system = (
            "Answer only from the numbered evidence. Cite each factual claim using [Source: "
            "document_name.pdf, Page N, Chunk: chunk_id]. Use only actual chunk IDs and document names "
            "from the evidence. If evidence is insufficient, abstain."
        )
        evidence_names = {}
        for source in evidence:
            evidence_names[source.chunk.id] = (
                source.chunk.document_id,
                source.chunk.page_number,
            )
        content = (
            f"Question: {state.question}\n\nEvidence:\n{context}\n\n"
            "Use document metadata supplied separately; never invent sources."
        )
        if self.llm and self.llm.is_configured():
            try:
                draft = self.llm.chat([
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ])
            except Exception as exc:
                state.errors.append(str(exc))
                draft = ""
        else:
            draft = ""
        if not draft:
            excerpts = []
            for source in evidence[:4]:
                page = f", Page {source.chunk.page_number}" if source.chunk.page_number is not None else ""
                name = source.chunk.source_name or source.chunk.document_id
                excerpts.append(
                    f"{source.chunk.text[:500].strip()} "
                    f"[Source: {name}{page}, Chunk: {source.chunk.id}]"
                )
            draft = "Document-grounded answer:\n\n" + "\n\n".join(excerpts)
        state.answer = draft
        state.grounded = True
        import re
        state.citations = re.findall(r"\[Source:[^\]]+\]", draft)
        state.latest_decision = f"Generated a document-grounded answer with {len(state.citations)} citation(s)."
        return state
