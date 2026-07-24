"""FAISS vector database management."""

from __future__ import annotations

import logging
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np

from backend.chunker import TextChunk
from backend.embeddings import DEFAULT_MODEL, embed_texts
from backend.utils import VECTORS_DIR, load_json, save_json

logger = logging.getLogger("insightrag.vector_store")

INDEX_FILE = "faiss.index"
METADATA_FILE = "metadata.json"
CHUNKS_FILE = "chunks.pkl"
CONFIG_FILE = "config.json"


class VectorStore:
    """FAISS-backed vector store with chunk metadata."""

    def __init__(self, store_dir: Path = VECTORS_DIR, embedding_model: str = DEFAULT_MODEL):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[TextChunk] = []
        self._load_if_exists()

    @property
    def index_path(self) -> Path:
        return self.store_dir / INDEX_FILE

    @property
    def metadata_path(self) -> Path:
        return self.store_dir / METADATA_FILE

    @property
    def chunks_path(self) -> Path:
        return self.store_dir / CHUNKS_FILE

    @property
    def config_path(self) -> Path:
        return self.store_dir / CONFIG_FILE

    def _load_if_exists(self) -> None:
        if not self.index_path.exists():
            return
        try:
            self.index = faiss.read_index(str(self.index_path))
            with open(self.chunks_path, "rb") as handle:
                self.chunks = pickle.load(handle)
            config = load_json(self.config_path) if self.config_path.exists() else {}
            self.embedding_model = config.get("embedding_model", self.embedding_model)
            logger.info("Loaded vector store with %d chunks", len(self.chunks))
        except Exception as exc:
            logger.warning("Failed to load vector store: %s", exc)
            self.index = None
            self.chunks = []

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """Embed and index new chunks. Returns number of chunks added."""
        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        vectors = embed_texts(texts, model_name=self.embedding_model)
        vectors = self._normalize(vectors)

        if self.index is None:
            dim = vectors.shape[1]
            self.index = faiss.IndexFlatIP(dim)

        self.index.add(vectors)
        self.chunks.extend(chunks)
        self._persist()
        logger.info("Added %d chunks (total: %d)", len(chunks), len(self.chunks))
        return len(chunks)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[TextChunk, float]]:
        """Return top-k chunks with similarity scores."""
        if self.index is None or len(self.chunks) == 0:
            return []

        query = query_vector.reshape(1, -1).astype(np.float32)
        query = self._normalize(query)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query, k)

        results: List[Tuple[TextChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def _persist(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        with open(self.chunks_path, "wb") as handle:
            pickle.dump(self.chunks, handle)
        save_json(
            self.config_path,
            {
                "embedding_model": self.embedding_model,
                "total_chunks": len(self.chunks),
            },
        )
        save_json(
            self.metadata_path,
            [asdict(chunk) for chunk in self.chunks],
        )

    def clear(self) -> None:
        """Remove all indexed data."""
        self.index = None
        self.chunks = []
        for path in (self.index_path, self.metadata_path, self.chunks_path, self.config_path):
            if path.exists():
                path.unlink()
        logger.info("Vector store cleared")

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def is_empty(self) -> bool:
        return self.chunk_count == 0
