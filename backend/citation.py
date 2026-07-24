"""Citation formatting and confidence scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from backend.retriever import RetrievedChunk


@dataclass
class Citation:
    """A source citation for an answer."""

    source_file: str
    page_number: int
    chunk_id: str
    chunk_index: int
    relevance_score: float
    excerpt: str

    def format(self) -> str:
        return (
            f"**{self.source_file}** — Page {self.page_number}, "
            f"Chunk {self.chunk_index + 1} (score: {self.relevance_score:.2f})"
        )


@dataclass
class AnswerResult:
    """Complete RAG answer with citations and confidence."""

    answer: str
    citations: List[Citation]
    confidence: float
    retrieved_chunks: List[RetrievedChunk]


def build_citations(retrieved: List[RetrievedChunk], max_excerpt_len: int = 200) -> List[Citation]:
    """Build citation objects from retrieved chunks."""
    citations: List[Citation] = []
    seen: set[str] = set()

    for item in retrieved:
        key = f"{item.source_file}:{item.chunk_id}"
        if key in seen:
            continue
        seen.add(key)

        excerpt = item.text.strip()
        if len(excerpt) > max_excerpt_len:
            excerpt = excerpt[:max_excerpt_len] + "..."

        citations.append(
            Citation(
                source_file=item.source_file,
                page_number=item.page_number,
                chunk_id=item.chunk_id,
                chunk_index=item.chunk.chunk_index,
                relevance_score=item.score,
                excerpt=excerpt,
            )
        )
    return citations


def compute_confidence(retrieved: List[RetrievedChunk], answer: str) -> float:
    """
    Estimate answer confidence from retrieval scores and answer quality.
    Returns a value between 0 and 100.
    """
    if not retrieved or answer.strip().lower() == "not found.":
        return 0.0

    top_scores = [item.score for item in retrieved[:3]]
    avg_score = sum(top_scores) / len(top_scores)
    base = min(max(avg_score * 100, 0), 99)

    if len(answer) < 10:
        base *= 0.7
    if "not found" in answer.lower():
        return max(base * 0.3, 5.0)

    return round(min(base, 98.0), 1)


def format_context_for_llm(retrieved: List[RetrievedChunk]) -> str:
    """Format retrieved chunks as context for the LLM."""
    parts: List[str] = []
    for idx, item in enumerate(retrieved, start=1):
        header = (
            f"[Chunk {idx} | {item.source_file} | Page {item.page_number} | "
            f"ID: {item.chunk_id}]"
        )
        parts.append(f"{header}\n{item.text}")
    return "\n\n---\n\n".join(parts)
