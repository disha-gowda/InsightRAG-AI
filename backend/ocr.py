"""EasyOCR text extraction from images and scanned documents."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List, Tuple

import easyocr
import numpy as np
from PIL import Image

from backend.image_processor import preprocess_for_ocr, pil_to_cv2

logger = logging.getLogger("insightrag.ocr")

_reader: easyocr.Reader | None = None


@lru_cache(maxsize=1)
def get_ocr_reader(languages: str = "en") -> easyocr.Reader:
    """Lazy-load EasyOCR reader (cached)."""
    global _reader
    if _reader is None:
        lang_list = [lang.strip() for lang in languages.split(",") if lang.strip()]
        logger.info("Loading EasyOCR with languages: %s", lang_list)
        _reader = easyocr.Reader(lang_list, gpu=False)
    return _reader


def extract_text_from_image(
    image: Image.Image,
    preprocess: bool = True,
    languages: str = "en",
) -> Tuple[str, float]:
    """
    Extract text from a PIL image using EasyOCR.

    Returns:
        Tuple of (extracted_text, average_confidence).
    """
    if preprocess:
        image = preprocess_for_ocr(image)

    reader = get_ocr_reader(languages)
    cv_image = pil_to_cv2(image)
    results = reader.readtext(cv_image)

    if not results:
        return "", 0.0

    lines: List[str] = []
    confidences: List[float] = []
    for _bbox, text, confidence in results:
        if text.strip():
            lines.append(text.strip())
            confidences.append(float(confidence))

    combined = "\n".join(lines)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return combined, avg_confidence


def is_scanned_page(text: str, min_chars: int = 50) -> bool:
    """Heuristic: page is likely scanned if native text is very sparse."""
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return True
    alpha_ratio = sum(c.isalpha() for c in cleaned) / max(len(cleaned), 1)
    return alpha_ratio < 0.3
