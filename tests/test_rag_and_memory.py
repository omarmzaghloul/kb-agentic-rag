from pathlib import Path

import numpy as np
import pytest

from memory import ConversationMemory, SessionMemory
from rag.chunking import chunk_text
from rag.retrieval import cosine_similarity, keyword_search
from rag.storage import VectorStore
from schemas import Chunk, ConversationMessage, Document, RetrievedChunk
from tools import ToolRegistry


def test_chunking_validates_config_and_handles_short_text():
    with pytest.raises(ValueError):
        chunk_text("text", 0, 0)
    with pytest.raises(ValueError):
        chunk_text("text", 10, 10)
    assert chunk_text("short text", 100, 10) == ["short text"]


def test_cosine_similarity_and_zero_vector():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])


def test_keyword_search_and_empty_store():
    store = VectorStore()
    assert keyword_search("learning", store, 5) == []
    document = Document("doc1", Path("doc1.txt"), "Learning science")
    chunk = Chunk("c1", "doc1", "Learning science", source_name="doc1.txt")
    store.add(document, [chunk], [[1.0, 0.0]])
    results = keyword_search("learning", store, 5)
    assert len(results) == 1
    assert results[0].chunk.id == "c1"


def test_storage_save_load_delete(tmp_path):
    store = VectorStore()
    document = Document("doc1", Path("doc1.txt"), "text")
    chunk = Chunk("c1", "doc1", "text", page_number=2, source_name="doc1.txt")
    store.add(document, [chunk], [[1.0, 0.0]])
    store.save(tmp_path)

    loaded = VectorStore()
    loaded.load(tmp_path)
    assert len(loaded.chunks) == 1
    assert loaded.chunks[0].page_number == 2

    loaded.delete_document("doc1")
    assert loaded.document_sources == {}
    assert loaded.chunks == []
    assert loaded.embeddings == []


def test_conversation_memory_isolated():
    sessions = SessionMemory()
    one = sessions.get("one")
    two = sessions.get("two")
    one.add_message(ConversationMessage("user", "question"))
    assert len(one.get_messages()) == 1
    assert two.get_messages() == []
    one.clear()
    assert one.get_messages() == []


def test_tool_registry():
    registry = ToolRegistry()
    registry.register("double", lambda value: value * 2)
    assert registry.execute("double", {"value": 3}).success
    assert not registry.execute("missing", {}).success
    assert not registry.execute("double", {}).success
