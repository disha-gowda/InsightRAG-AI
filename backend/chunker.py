"""Text chunking for RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.loader import DocumentContent, PageContent


def _word_count(text: str) -> int:
    return len(text.split())


@dataclass
class TextChunk:
    """A single chunk with metadata for retrieval."""

    chunk_id: str
    text: str
    page_number: int
    source_file: str
    chunk_index: int
    is_scanned: bool = False
    ocr_confidence: float = 1.0


def chunk_document(
    document: DocumentContent,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> List[TextChunk]:
    """Split a document into overlapping chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=_word_count,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[TextChunk] = []
    global_index = 0

    for page in document.pages:
        page_chunks = _chunk_page(page, splitter, global_index)
        chunks.extend(page_chunks)
        global_index += len(page_chunks)

    return chunks


def _chunk_page(
    page: PageContent,
    splitter: RecursiveCharacterTextSplitter,
    start_index: int,
) -> List[TextChunk]:
    if not page.text.strip():
        return []

    splits = splitter.split_text(page.text)
    result: List[TextChunk] = []

    for local_idx, text in enumerate(splits):
        chunk_index = start_index + local_idx
        result.append(
            TextChunk(
                chunk_id=f"{page.source_file}_p{page.page_number}_c{local_idx}",
                text=text,
                page_number=page.page_number,
                source_file=page.source_file,
                chunk_index=chunk_index,
                is_scanned=page.is_scanned,
                ocr_confidence=page.ocr_confidence,
            )
        )
    return result


def chunk_documents(
    documents: List[DocumentContent],
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> List[TextChunk]:
    """Chunk multiple documents."""
    all_chunks: List[TextChunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return all_chunks
