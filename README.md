# Intelligent Document Analysis & AI Question Answering System

An AI-powered assistant that reads your documents and lets you ask questions
about them in plain English — with answers grounded in the source text and
citations back to the exact document and page.

## What it does

- Upload PDF, DOCX, TXT, CSV, Excel, PPTX, or image files (with OCR for
  scanned pages/images).
- Extracts, cleans, and chunks the text.
- Generates semantic embeddings and stores them in a local vector database
  (ChromaDB — no server required, no data leaves your machine unless you
  enable Claude-powered answers).
- Ask questions; the system retrieves the most *semantically* relevant
  passages (not just keyword matches) and returns an answer with a
  confidence score and source citations.
- Extractive summaries, keyword extraction, named entities, and (with an
  API key) deep AI insights: executive summary, risks, action items,
  requirements, assumptions.
- Analytics dashboard, per-session search history, and a clean multi-page
  Streamlit UI.

## Architecture

```
Upload → Extract (document_loader + ocr_engine) → Preprocess (text_cleaner)
      → Chunk (chunker) → Embed (embeddings) → Store (vector_store, ChromaDB)
      → [User asks a question] → Retrieve (qa_engine) → Generate answer
      → Display with sources (app.py) → Log to history (database, SQLite)
```

```
doc_qa_system/
├── app.py                  # Streamlit UI (all pages)
├── config.py                # Central configuration (env-var driven)
├── requirements.txt
├── modules/
│   ├── document_loader.py   # PDF/DOCX/TXT/CSV/Excel/PPTX/image loaders
│   ├── ocr_engine.py        # Tesseract OCR wrapper
│   ├── text_cleaner.py      # Cleaning, sentence/paragraph split, lang detect
│   ├── chunker.py           # Sentence-aware overlapping chunking
│   ├── embeddings.py        # sentence-transformers wrapper
│   ├── vector_store.py      # ChromaDB persistent vector store
│   ├── qa_engine.py         # Retrieval + grounded answer generation
│   ├── analyzer.py          # Summaries, keywords, entities, structure
│   ├── database.py          # SQLite: document metadata + QA history
│   ├── pipeline.py          # Orchestrates the full ingestion workflow
│   └── utils.py             # Logging, timing decorator, id helpers
├── tests/
│   └── test_basic.py        # Unit tests for deterministic modules
├── data/                    # Uploaded files, vector DB, SQLite DB (created at runtime)
└── logs/                    # app.log (created at runtime)
```

### Why this design

- **Modular, single-responsibility modules** — each file does one job and
  can be tested, replaced, or extended independently (e.g. swap
  `sentence-transformers` for an API-based embedding model by only editing
  `embeddings.py`).
- **Two-tier answer generation** — a fully offline extractive mode (returns
  the most relevant excerpt verbatim, zero hallucination risk, no API key
  needed) and an optional Claude-powered mode for fluent, synthesized
  answers. The app works out of the box either way.
- **No hallucination by design** — the LLM prompt restricts Claude to only
  the retrieved excerpts and instructs it to say plainly when the answer
  isn't in the documents, rather than guessing.

## Installation

**Prerequisites:** Python 3.10+, and the Tesseract OCR binary for scanned
documents/images (optional if you don't need OCR):

```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract
```

**Set up the project:**

```bash
cd doc_qa_system
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Optional but recommended, for named-entity recognition:
python -m spacy download en_core_web_sm
```

**Optional — enable Claude-powered answers and deep AI insights:**

```bash
export ANTHROPIC_API_KEY="your-key-here"
```

Without this, the app runs fully offline in extractive mode.

## Running

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

## Configuration

All tunables live in `config.py` and can be overridden with environment
variables without editing code:

| Variable | Default | Purpose |
|---|---|---|
| `CHUNK_SIZE` | 800 | Characters per chunk |
| `CHUNK_OVERLAP` | 150 | Overlap between chunks |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `TOP_K_RESULTS` | 5 | Chunks retrieved per question |
| `MIN_SIMILARITY_SCORE` | 0.15 | Minimum similarity to consider a match |
| `ANTHROPIC_API_KEY` | (unset) | Enables LLM-powered answers/insights |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | Model used for answers/insights |
| `OCR_LANGUAGE` | `eng` | Tesseract language code |

## Testing

```bash
pytest tests/test_basic.py -v
```

Covers text cleaning, chunking, keyword/structure extraction, and the
database layer — everything that doesn't require downloading an ML model.
(Retrieval and embedding quality are best verified by running the app
directly against a few real documents, since they depend on a downloaded
model and are more meaningfully judged qualitatively.)

## Deployment notes

- This is a single-process Streamlit app; for local/personal or small-team
  use, `streamlit run app.py` on a machine (or a small VM/container) is
  enough.
- The vector database and SQLite history persist to disk under `data/`, so
  the app resumes with prior documents/history on restart — *except* the
  in-memory `doc_texts` cache used for the Summary/Insights pages, which is
  session-only; re-upload a document to regenerate those views after a
  restart (the vector index and Q&A capability are unaffected).
- For multi-user deployment behind a real login, put Streamlit behind a
  reverse proxy (e.g. nginx) with auth, or deploy via Streamlit Community
  Cloud / a container platform of your choice.

## Known limitations (be upfront about these)

- DOCX/PPTX don't have a native "page" concept, so citations for those
  formats reference logical sections (paragraphs/slides) rather than a
  printed page number.
- Offline extractive mode returns the best-matching excerpt rather than a
  synthesized sentence — accurate, but less fluent than the LLM mode.
- Named-entity recognition requires the `en_core_web_sm` spaCy model; without
  it, only dates and monetary values are detected (via regex).
- This is a portfolio-grade reference implementation, not a hardened
  production system — add auth, rate limiting, and input size limits before
  exposing it beyond trusted local/team use.
