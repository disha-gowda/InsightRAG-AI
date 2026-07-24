# InsightRAG AI – Multimodal Document Intelligence Platform

Chat with your documents — PDFs, scanned images, invoices, medical reports, and more — with **citation-backed answers** powered by RAG (Retrieval-Augmented Generation).

## Features

- **Multi-format ingestion** — PDF, images (PNG/JPG/TIFF), and ZIP archives
- **OCR pipeline** — EasyOCR with OpenCV preprocessing for scanned documents
- **Table extraction** — PyMuPDF table detection embedded in chunks
- **Image extraction** — Embedded PDF images saved and previewed in the UI
- **Semantic search** — FAISS + Sentence Transformers (`all-MiniLM-L6-v2`)
- **Citation-based answers** — Every response includes source file, page, and chunk
- **Confidence scoring** — Retrieval-based confidence estimate
- **LLM support** — OpenAI GPT, Google Gemini, or extractive fallback (no API key needed)

## Architecture

```
Upload → Document Processing (OCR + Tables + Images)
       → Text Chunking (~400 words)
       → Embedding Generation
       → FAISS Vector Store
       → User Question → Similarity Search → LLM → Cited Answer
```

## Project Structure

```
InsightRAG-AI/
├── app.py                  # Streamlit UI
├── requirements.txt
├── README.md
├── .env.example
├── data/
│   ├── uploads/            # Saved uploads
│   ├── processed/          # Extracted images
│   └── vectors/            # FAISS index + metadata
├── backend/
│   ├── loader.py           # PDF/image loading
│   ├── ocr.py              # EasyOCR
│   ├── image_processor.py  # OpenCV preprocessing
│   ├── table_extractor.py  # Table extraction
│   ├── chunker.py          # Text splitting
│   ├── embeddings.py       # Sentence Transformers
│   ├── vector_store.py     # FAISS management
│   ├── retriever.py        # Similarity search
│   ├── llm.py              # LLM integration
│   ├── prompt.py           # Prompt templates
│   ├── citation.py         # Citation formatting
│   └── utils.py
├── models/                 # Optional local model cache
└── assets/
```

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate  # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** First run downloads EasyOCR and Sentence Transformer models (~500 MB).

### 3. Configure LLM (optional)

```bash
copy .env.example .env
```

Add your API key for richer answers:

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `OPENAI_MODEL` | Model name (default: `gpt-4o-mini`) |
| `GOOGLE_API_KEY` | Google Gemini API key |
| `GEMINI_MODEL` | Gemini model (default: `gemini-1.5-flash`) |

Without an API key, the app uses an **extractive fallback** that returns the most relevant sentence from retrieved chunks.

### 4. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

1. **Sidebar** — Upload PDFs, images, or a ZIP of documents
2. Click **Build Knowledge Base** to process and index
3. Type a question (e.g., *"What is the account number?"*)
4. Click **Ask** — get an answer with confidence score and citations

## Example Workflow

**Upload:** `invoice.pdf`

**Question:** *What is the account number?*

**Answer:**
```
Account Number: 458763294
Confidence: 92%
Source: Invoice.pdf — Page 2, Chunk 11
```

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| OCR | EasyOCR |
| Image Processing | OpenCV |
| PDF Parsing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Vector DB | FAISS |
| Orchestration | LangChain |
| LLM | OpenAI / Gemini |

## Skills Demonstrated

| Domain | Skills |
|--------|--------|
| RAG | Document chunking, retrieval pipelines, prompt grounding |
| NLP | Embeddings, semantic search, text preprocessing |
| Computer Vision | OCR, image enhancement, scanned document processing |
| Multimodal AI | Combined text and image understanding |
| Vector Databases | FAISS indexing, similarity search |
| LLM Integration | LangChain orchestration, prompt engineering |
| Backend | Modular Python architecture |
| Frontend | Interactive Streamlit interface |
| Explainable AI | Citation-based answers, confidence scoring |

## License

MIT
