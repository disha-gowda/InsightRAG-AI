"""Embedding generation using Sentence Transformers."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("insightrag.embeddings")

EMBEDDING_MODELS = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
    "paraphrase-MiniLM-L6-v2": "sentence-transformers/paraphrase-MiniLM-L6-v2",
}

DEFAULT_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=3)
def get_embedding_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model."""
    model_id = EMBEDDING_MODELS.get(model_name, model_name)
    logger.info("Loading embedding model: %s", model_id)
    return SentenceTransformer(model_id)


def embed_texts(texts: List[str], model_name: str = DEFAULT_MODEL) -> np.ndarray:
    """Embed a list of texts; returns (n, dim) float32 array."""
    if not texts:
        return np.array([], dtype=np.float32).reshape(0, 384)
    model = get_embedding_model(model_name)
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return vectors.astype(np.float32)


def embed_query(query: str, model_name: str = DEFAULT_MODEL) -> np.ndarray:
    """Embed a single query string."""
    return embed_texts([query], model_name=model_name)[0]
