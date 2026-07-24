"""Document loading for PDFs and images."""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
from PIL import Image

from backend.ocr import extract_text_from_image, is_scanned_page
from backend.utils import PROCESSED_DIR, UPLOADS_DIR

logger = logging.getLogger("insightrag.loader")

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
SUPPORTED_DOC_EXTENSIONS = {".pdf"} | SUPPORTED_IMAGE_EXTENSIONS


@dataclass
class PageContent:
    """Content extracted from a single document page."""

    page_number: int
    text: str
    source_file: str
    is_scanned: bool = False
    ocr_confidence: float = 1.0
    images: List[dict] = field(default_factory=list)
    tables: List[str] = field(default_factory=list)


@dataclass
class DocumentContent:
    """Full parsed document."""

    file_name: str
    file_path: str
    pages: List[PageContent]
    total_pages: int


def save_upload(uploaded_file, dest_dir: Path = UPLOADS_DIR) -> Path:
    """Save an uploaded Streamlit file to disk."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / uploaded_file.name
    with open(dest_path, "wb") as handle:
        handle.write(uploaded_file.getbuffer())
    return dest_path


def extract_tables_from_page(page: fitz.Page) -> List[str]:
    """Extract tables from a PDF page as markdown-like strings."""
    tables: List[str] = []
    try:
        found = page.find_tables()
        for idx, table in enumerate(found.tables):
            rows = table.extract()
            if not rows:
                continue
            lines = []
            for row in rows:
                cells = [str(cell).strip() if cell else "" for cell in row]
                lines.append(" | ".join(cells))
            tables.append(f"Table {idx + 1}:\n" + "\n".join(lines))
    except Exception as exc:
        logger.debug("Table extraction skipped: %s", exc)
    return tables


def extract_images_from_page(page: fitz.Page, page_num: int, doc_name: str) -> List[dict]:
    """Extract embedded images from a PDF page."""
    images: List[dict] = []
    img_dir = PROCESSED_DIR / doc_name / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    for img_index, img in enumerate(page.get_images(full=True)):
        try:
            xref = img[0]
            base = page.parent.extract_image(xref)
            img_bytes = base["image"]
            ext = base.get("ext", "png")
            img_path = img_dir / f"page{page_num}_img{img_index}.{ext}"
            with open(img_path, "wb") as handle:
                handle.write(img_bytes)
            images.append(
                {
                    "path": str(img_path),
                    "page": page_num,
                    "index": img_index,
                    "caption": f"Image on page {page_num}",
                }
            )
        except Exception as exc:
            logger.debug("Image extraction failed: %s", exc)
    return images


def load_pdf(file_path: Path, use_ocr: bool = True) -> DocumentContent:
    """Load and parse a PDF file."""
    doc = fitz.open(str(file_path))
    pages: List[PageContent] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1
        native_text = page.get_text("text").strip()
        tables = extract_tables_from_page(page)
        images = extract_images_from_page(page, page_num, file_path.stem)

        scanned = is_scanned_page(native_text)
        ocr_confidence = 1.0
        final_text = native_text

        if use_ocr and scanned:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            ocr_text, ocr_confidence = extract_text_from_image(img)
            final_text = ocr_text if ocr_text.strip() else native_text

        if tables:
            final_text += "\n\n" + "\n\n".join(tables)

        pages.append(
            PageContent(
                page_number=page_num,
                text=final_text.strip(),
                source_file=file_path.name,
                is_scanned=scanned,
                ocr_confidence=ocr_confidence,
                images=images,
                tables=tables,
            )
        )

    doc.close()
    return DocumentContent(
        file_name=file_path.name,
        file_path=str(file_path),
        pages=pages,
        total_pages=len(pages),
    )


def load_image(file_path: Path) -> DocumentContent:
    """Load and OCR a standalone image file."""
    img = Image.open(file_path)
    text, confidence = extract_text_from_image(img)

    page = PageContent(
        page_number=1,
        text=text,
        source_file=file_path.name,
        is_scanned=True,
        ocr_confidence=confidence,
        images=[{"path": str(file_path), "page": 1, "index": 0, "caption": file_path.name}],
    )
    return DocumentContent(
        file_name=file_path.name,
        file_path=str(file_path),
        pages=[page],
        total_pages=1,
    )


def load_document(file_path: Path, use_ocr: bool = True) -> DocumentContent:
    """Load a document based on file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(file_path, use_ocr=use_ocr)
    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return load_image(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")


def extract_zip(zip_path: Path, dest_dir: Optional[Path] = None) -> List[Path]:
    """Extract supported documents from a ZIP archive."""
    dest_dir = dest_dir or UPLOADS_DIR / zip_path.stem
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[Path] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.namelist():
            if member.endswith("/"):
                continue
            member_path = Path(member)
            if member_path.suffix.lower() not in SUPPORTED_DOC_EXTENSIONS:
                continue
            target = dest_dir / member_path.name
            with archive.open(member) as source, open(target, "wb") as dest:
                dest.write(source.read())
            extracted.append(target)
    return extracted
