"""Similarity search over the vector store."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

from backend.chunker import TextChunk
from backend.embeddings import embed_query
from backend.vector_store import VectorStore

logger = logging.getLogger("insightrag.retriever")


@dataclass
class RetrievedChunk:
    """A chunk returned from similarity search."""

    chunk: TextChunk
    score: float

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def page_number(self) -> int:
        return self.chunk.page_number

    @property
    def source_file(self) -> str:
        return self.chunk.source_file

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


def retrieve(
    query: str,
    vector_store: VectorStore,
    top_k: int = 5,
) -> List[RetrievedChunk]:
    """Embed the query and retrieve the most relevant chunks."""
    if vector_store.is_empty:
        logger.warning("Vector store is empty; nothing to retrieve")
        return []

    query_vector = embed_query(query, model_name=vector_store.embedding_model)
    results: List[Tuple[TextChunk, float]] = vector_store.search(query_vector, top_k=top_k)

    return [RetrievedChunk(chunk=chunk, score=score) for chunk, score in results]
