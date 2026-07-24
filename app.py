"""InsightRAG AI – Multimodal Document Intelligence Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from backend.chunker import chunk_documents
from backend.embeddings import DEFAULT_MODEL, EMBEDDING_MODELS
from backend.loader import (
    DocumentContent,
    extract_zip,
    load_document,
    save_upload,
)
from backend.llm import ask
from backend.utils import UPLOADS_DIR, logger
from backend.vector_store import VectorStore

st.set_page_config(
    page_title="InsightRAG AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.2rem; }
    .sub-header { color: #666; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem 1.5rem; border-radius: 12px; color: white;
    }
    .answer-box {
        background: #f8f9fa; border-left: 4px solid #667eea;
        padding: 1.2rem; border-radius: 8px; margin: 1rem 0;
    }
    .citation-box {
        background: #fff; border: 1px solid #e0e0e0;
        padding: 0.8rem; border-radius: 8px; margin: 0.5rem 0;
    }
    .confidence-high { color: #28a745; font-weight: 600; }
    .confidence-mid { color: #ffc107; font-weight: 600; }
    .confidence-low { color: #dc3545; font-weight: 600; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_session_state() -> None:
    defaults = {
        "vector_store": None,
        "indexed_files": [],
        "documents": [],
        "embedding_model": DEFAULT_MODEL,
        "llm_provider": "auto",
        "kb_built": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_vector_store() -> VectorStore:
    if st.session_state.vector_store is None:
        st.session_state.vector_store = VectorStore(
            embedding_model=st.session_state.embedding_model
        )
    return st.session_state.vector_store


def confidence_class(score: float) -> str:
    if score >= 75:
        return "confidence-high"
    if score >= 45:
        return "confidence-mid"
    return "confidence-low"


def process_uploads(uploaded_files, use_ocr: bool = True) -> list[DocumentContent]:
    documents: list[DocumentContent] = []
    for uploaded in uploaded_files:
        try:
            saved = save_upload(uploaded)
            if saved.suffix.lower() == ".zip":
                extracted = extract_zip(saved)
                for path in extracted:
                    doc = load_document(path, use_ocr=use_ocr)
                    documents.append(doc)
                    st.session_state.indexed_files.append(path.name)
            else:
                doc = load_document(saved, use_ocr=use_ocr)
                documents.append(doc)
                st.session_state.indexed_files.append(saved.name)
        except Exception as exc:
            st.error(f"Failed to process {uploaded.name}: {exc}")
            logger.exception("Upload processing failed")
    return documents


def build_knowledge_base(documents: list[DocumentContent]) -> int:
    if not documents:
        return 0
    chunks = chunk_documents(documents, chunk_size=400, chunk_overlap=50)
    store = get_vector_store()
    return store.add_chunks(chunks)


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### ⚙️ Settings")

        st.session_state.embedding_model = st.selectbox(
            "Embedding Model",
            options=list(EMBEDDING_MODELS.keys()),
            index=list(EMBEDDING_MODELS.keys()).index(st.session_state.embedding_model),
        )

        st.session_state.llm_provider = st.selectbox(
            "LLM Provider",
            options=["auto", "openai", "gemini"],
            help="Set OPENAI_API_KEY or GOOGLE_API_KEY in .env",
        )

        st.divider()
        st.markdown("### 📤 Upload Documents")

        pdf_files = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
        )
        image_files = st.file_uploader(
            "Upload Images",
            type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
            accept_multiple_files=True,
            key="image_uploader",
        )
        zip_files = st.file_uploader(
            "Upload ZIP of Documents",
            type=["zip"],
            accept_multiple_files=True,
            key="zip_uploader",
        )

        use_ocr = st.checkbox("Enable OCR for scanned pages", value=True)

        all_uploads = []
        for group in (pdf_files, image_files, zip_files):
            if group:
                all_uploads.extend(group)

        if st.button("🔨 Build Knowledge Base", type="primary", use_container_width=True):
            if not all_uploads:
                st.warning("Please upload at least one document.")
            else:
                with st.spinner("Processing documents..."):
                    docs = process_uploads(all_uploads, use_ocr=use_ocr)
                    st.session_state.documents.extend(docs)
                    count = build_knowledge_base(docs)
                    st.session_state.kb_built = count > 0
                    if count:
                        st.success(f"Indexed {count} chunks from {len(docs)} document(s).")
                    else:
                        st.warning("No text extracted from uploaded files.")

        if st.button("🗑️ Clear Vector Database", use_container_width=True):
            store = get_vector_store()
            store.clear()
            st.session_state.indexed_files = []
            st.session_state.documents = []
            st.session_state.kb_built = False
            st.session_state.vector_store = VectorStore(
                embedding_model=st.session_state.embedding_model
            )
            st.success("Vector database cleared.")

        st.divider()
        store = get_vector_store()
        st.metric("Indexed Chunks", store.chunk_count)
        if st.session_state.indexed_files:
            st.caption("Documents:")
            for name in st.session_state.indexed_files:
                st.caption(f"• {name}")


def render_main() -> None:
    st.markdown('<p class="main-header">📄 InsightRAG AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Multimodal Document Intelligence — Chat with your PDFs, '
        "images, invoices, and reports with citation-backed answers.</p>",
        unsafe_allow_html=True,
    )

    store = get_vector_store()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Documents Indexed", len(set(st.session_state.indexed_files)))
    with col2:
        st.metric("Total Chunks", store.chunk_count)
    with col3:
        st.metric("Embedding Model", st.session_state.embedding_model)

    if st.session_state.kb_built or not store.is_empty:
        st.success("✅ Knowledge base ready — ask a question below.")
    else:
        st.info("Upload documents in the sidebar and click **Build Knowledge Base** to begin.")

    st.divider()

    question = st.text_input(
        "Questions",
        placeholder="What is the invoice number?",
        key="question_input",
    )

    ask_col, _ = st.columns([1, 4])
    with ask_col:
        ask_clicked = st.button("Ask", type="primary", use_container_width=True)

    if ask_clicked and question.strip():
        if store.is_empty:
            st.error("Knowledge base is empty. Upload and index documents first.")
        else:
            with st.spinner("Searching documents and generating answer..."):
                result = ask(
                    question.strip(),
                    store,
                    top_k=5,
                    provider=st.session_state.llm_provider,
                )

            st.markdown("### Output")
            st.markdown(f'<div class="answer-box">{result.answer}</div>', unsafe_allow_html=True)

            conf_class = confidence_class(result.confidence)
            st.markdown(
                f'**Confidence:** <span class="{conf_class}">{result.confidence}%</span>',
                unsafe_allow_html=True,
            )

            if result.citations:
                st.markdown("### Sources")
                for cite in result.citations:
                    st.markdown(
                        f'<div class="citation-box">'
                        f"<strong>{cite.source_file}</strong><br>"
                        f"Page {cite.page_number} · Chunk {cite.chunk_index + 1}<br>"
                        f"<em>{cite.excerpt}</em>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            with st.expander("Retrieved Chunks (debug)"):
                for item in result.retrieved_chunks:
                    st.markdown(
                        f"**{item.source_file}** — Page {item.page_number} "
                        f"(score: {item.score:.3f})"
                    )
                    st.text(item.text[:500] + ("..." if len(item.text) > 500 else ""))

    if st.session_state.documents:
        st.divider()
        st.markdown("### 📑 Extracted Document Preview")
        for doc in st.session_state.documents:
            with st.expander(f"{doc.file_name} ({doc.total_pages} page(s))"):
                for page in doc.pages:
                    st.markdown(f"**Page {page.page_number}**")
                    if page.is_scanned:
                        st.caption(f"Scanned page · OCR confidence: {page.ocr_confidence:.0%}")
                    st.text(page.text[:1000] + ("..." if len(page.text) > 1000 else ""))
                    if page.images:
                        st.markdown("**Extracted Images:**")
                        for img in page.images[:3]:
                            img_path = Path(img["path"])
                            if img_path.exists():
                                st.image(str(img_path), caption=img.get("caption", ""), width=300)


def main() -> None:
    init_session_state()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
