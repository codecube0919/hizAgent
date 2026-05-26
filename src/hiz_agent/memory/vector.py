"""Vector memory and RAG retrieval."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import chromadb


@dataclass
class MemoryDocument:
    """A document chunk stored in vector memory."""

    id: str
    text: str
    metadata: dict[str, str]


@dataclass
class RetrievedChunk:
    """A chunk returned by similarity search."""

    id: str
    text: str
    score: float
    metadata: dict[str, str]


class VectorMemory:
    """Simple Chroma-backed long-term memory."""

    def __init__(self, persist_dir: str, collection_name: str = "hiz_agent_memory") -> None:
        """Initialize persistent vector store."""
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def add_documents(self, documents: list[MemoryDocument]) -> None:
        """Insert documents into the collection."""
        if not documents:
            return
        self._collection.add(
            ids=[doc.id for doc in documents],
            documents=[doc.text for doc in documents],
            metadatas=[doc.metadata for doc in documents],
        )

    def add_texts(self, texts: list[str], source: str = "manual") -> None:
        """Add raw texts with generated ids."""
        docs = [
            MemoryDocument(
                id=hashlib.sha256(f"{source}:{index}:{text}".encode()).hexdigest(),
                text=text,
                metadata={"source": source},
            )
            for index, text in enumerate(texts)
            if text.strip()
        ]
        self.add_documents(docs)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Retrieve the most similar chunks for a query."""
        if not query.strip():
            return []
        result = self._collection.query(query_texts=[query], n_results=top_k)
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for index, doc_id in enumerate(ids):
            distance = distances[index] if index < len(distances) else 1.0
            metadata = metadatas[index] if index < len(metadatas) else {}
            text = documents[index] if index < len(documents) else ""
            chunks.append(
                RetrievedChunk(
                    id=doc_id,
                    text=text,
                    score=max(0.0, 1.0 - float(distance)),
                    metadata=metadata or {},
                )
            )
        return chunks

    def format_context(self, query: str, top_k: int = 3) -> str:
        """Return a prompt-ready context block."""
        chunks = self.search(query, top_k=top_k)
        if not chunks:
            return "No relevant knowledge found."
        lines = ["Relevant knowledge:"]
        for chunk in chunks:
            lines.append(f"- ({chunk.score:.2f}) {chunk.text}")
        return "\n".join(lines)
