"""Index question-and-answer chunks from PDFs."""

from pathlib import Path

from rag.chunking import chunk_questions_and_answers
from rag.embeddings import EmbeddingModel
from rag.parsing import extract_text_from_pdf
from rag.storage import VectorStore


def index_document(
    path: str | Path, embedding_model: EmbeddingModel, store: VectorStore
) -> list[dict]:
    """Embed and store the PDF's question-and-answer chunks, then return them."""
    pdf_path = Path(path)
    text = extract_text_from_pdf(str(pdf_path))
    chunks = chunk_questions_and_answers(text)
    for chunk in chunks:
        chunk["document_name"] = pdf_path.name

    embeddings = embedding_model.embed_texts([chunk["text"] for chunk in chunks])
    store.add(chunks, embeddings, source_path=pdf_path)
    return chunks
