"""Run an interactive check of PDF ingestion and retrieval."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from rag.embeddings import EmbeddingModel
    from rag.ingestion import index_document
    from rag.retrieval import hybrid_search, keyword_search, semantic_search
    from rag.storage import VectorStore

    model_name = input("Embedding model: ")
    pdf_path = input("PDF path: ")
    query = input("Query: ")
    method = input("Search method (semantic/keyword/hybrid): ").strip().lower()
    top_k = int(input("Top K: "))

    model = EmbeddingModel(model_name)
    store = VectorStore()
    index_document(pdf_path, model, store)

    if method == "semantic":
        results = semantic_search(model.embed_query(query), store, top_k)
    elif method == "keyword":
        results = keyword_search(query, store, top_k)
    else:
        results = hybrid_search(query, model.embed_query(query), store, top_k)

    for result in results:
        print(result.chunk)
