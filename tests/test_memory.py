"""Tests for vector memory and RAG."""

import tempfile

from hiz_agent.memory.vector import VectorMemory


def test_vector_memory_search_returns_relevant_chunk() -> None:
    """Vector memory should retrieve ingested content."""
    with tempfile.TemporaryDirectory() as tmpdir:
        memory = VectorMemory(tmpdir)
        memory.add_texts(
            [
                "hizAgent is a minimal AI agent framework for learning.",
                "Unrelated content about cooking pasta.",
            ],
            source="test",
        )
        chunks = memory.search("AI agent framework", top_k=1)
        assert len(chunks) == 1
        assert "hizAgent" in chunks[0].text
