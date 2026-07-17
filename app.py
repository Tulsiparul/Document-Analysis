"""
app.py
======
Streamlit front-end for the Intelligent Document Analysis & AI Question
Answering System. Thin UI layer only -- all real work happens in
modules/pipeline.py, modules/qa_engine.py, modules/analyzer.py and
modules/database.py.

Run with:  streamlit run app.py
"""

import time
from pathlib import Path

import streamlit as st

import config
from modules import database
from modules.document_loader import DocumentLoadError
from modules.pipeline import process_document
from modules.qa_engine import QAEngine
from modules.utils import get_logger, new_id
from modules import analyzer

logger = get_logger(__name__)

st.set_page_config(page_title="AI Document Intelligence", page_icon="📄", layout="wide")
database.init_db()

# ------------------------------------------------------------------ #
# Session state
# ------------------------------------------------------------------ #
if "session_id" not in st.session_state:
    st.session_state.session_id = new_id()
if "doc_texts" not in st.session_state:
    st.session_state.doc_texts = {}  # file_name -> full_text, cached for Summary/Insights pages
if "qa_engine" not in st.session_state:
    st.session_state.qa_engine = None  # lazy-loaded, embedding model is heavy to import


def get_qa_engine() -> QAEngine:
    if st.session_state.qa_engine is None:
        with st.spinner("Loading AI engine (first time only)..."):
            st.session_state.qa_engine = QAEngine()
    return st.session_state.qa_engine


# ------------------------------------------------------------------ #
# Sidebar navigation
# ------------------------------------------------------------------ #
PAGES = [
    "🏠 Home",
    "📤 Upload Documents",
    "📚 View Documents",
    "📝 Document Summary",
    "💬 Ask Questions",
    "🧠 AI Insights",
    "🕘 Search History",
    "📊 Analytics Dashboard",
    "⚙️ Settings",
]
st.sidebar.title("📄 AI Document Intelligence")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.divider()
mode = "Claude-powered (LLM)" if config.USE_LLM_ANSWERS else "Offline / extractive"
st.sidebar.caption(f"Answer mode: **{mode}**")
st.sidebar.caption(f"Documents indexed: **{database.get_dashboard_stats()['total_documents']}**")


# ==================================================================== #
# HOME
# ==================================================================== #
if page == "🏠 Home":
    st.title("Intelligent Document Analysis & AI Question Answering System")
    st.markdown(
        """
        Upload requirement docs, policies, reports, meeting minutes, or research
        papers and ask questions about them in plain English. The system reads
        the documents, understands their *meaning* (not just keywords), and
        answers with a confidence score and a citation back to the exact
        document and page it came from.
        """
    )
    stats = database.get_dashboard_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", stats["total_documents"])
    c2.metric("Pages processed", stats["total_pages"])
    c3.metric("Words indexed", f"{stats['total_words']:,}")
    c4.metric("Questions asked", stats["total_questions"])

    st.divider()
    st.subheader("How it works")
    st.markdown(
        """
        1. **Upload** one or more documents (PDF, DOCX, TXT, CSV, Excel, PPTX, or images).
        2. The system **extracts, cleans, and chunks** the text, then generates
           **semantic embeddings** and stores them in a local vector database.
        3. **Ask a question** — it retrieves the most relevant passages by meaning,
           not keywords, and generates a grounded answer with sources.
        """
    )
    if not config.USE_LLM_ANSWERS:
        st.info(
            "Running in **offline extractive mode** — answers are returned as the "
            "most relevant excerpt verbatim. Set the `ANTHROPIC_API_KEY` environment "
            "variable and restart to enable fluent, synthesized answers via Claude."
        )


# ==================================================================== #
# UPLOAD
# ==================================================================== #
elif page == "📤 Upload Documents":
    st.title("📤 Upload Documents")
    st.caption(f"Supported: {', '.join(sorted(config.SUPPORTED_EXTENSIONS))}")

    uploaded_files = st.file_uploader(
        "Drag and drop files here", accept_multiple_files=True,
        type=[e.lstrip(".") for e in config.SUPPORTED_EXTENSIONS],
    )

    if uploaded_files and st.button("Process documents", type="primary"):
        progress = st.progress(0, text="Starting...")
        results, errors = [], []

        for i, uf in enumerate(uploaded_files):
            progress.progress(i / len(uploaded_files), text=f"Processing {uf.name}...")
            dest = Path(config.UPLOAD_DIR) / uf.name
            dest.write_bytes(uf.getbuffer())
            try:
                result = process_document(str(dest))
                st.session_state.doc_texts[result["file_name"]] = result["full_text"]
                results.append(result)
            except DocumentLoadError as e:
                errors.append(str(e))
                logger.warning(f"Failed to process {uf.name}: {e}")

        progress.progress(1.0, text="Done")
        time.sleep(0.3)
        progress.empty()

        for r in results:
            st.success(
                f"✅ **{r['file_name']}** — {r['num_pages']} page(s), "
                f"{r['num_words']:,} words, {r['num_chunks']} chunks, "
                f"processed in {r['processing_seconds']}s (language: {r['language']})"
            )
        for e in errors:
            st.error(f"❌ {e}")


# ==================================================================== #
# VIEW DOCUMENTS
# ==================================================================== #
elif page == "📚 View Documents":
    st.title("📚 Uploaded Documents")
    docs = database.list_documents()
    if not docs:
        st.info("No documents uploaded yet. Go to **Upload Documents** first.")
    else:
        for d in docs:
            with st.expander(f"📄 {d['file_name']}  ·  {d['num_pages']} page(s)  ·  {d['num_words']:,} words"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Chunks", d["num_chunks"])
                c2.metric("Processing time", f"{d['processing_seconds']:.2f}s")
                c3.metric("Uploaded", d["upload_time"][:19].replace("T", " "))
                if st.button("🗑️ Delete", key=f"del_{d['document_id']}"):
                    from modules.vector_store import VectorStore
                    VectorStore().delete_document(d["document_id"])
                    database.delete_document(d["document_id"])
                    st.rerun()


# ==================================================================== #
# DOCUMENT SUMMARY
# ==================================================================== #
elif page == "📝 Document Summary":
    st.title("📝 Document Summary")
    docs = database.list_documents()
    if not docs:
        st.info("No documents uploaded yet.")
    else:
        names = [d["file_name"] for d in docs]
        choice = st.selectbox("Select a document", names)
        text = st.session_state.doc_texts.get(choice)
        if not text:
            st.warning(
                "This document's cached text isn't in the current session "
                "(app was restarted). Re-upload it to regenerate the summary."
            )
        else:
            n = st.slider("Summary length (sentences)", 3, 10, 5)
            summary = analyzer.extractive_summary(text, num_sentences=n)
            st.subheader("Extractive Summary")
            st.write(summary)

            keywords = analyzer.extract_keywords(text)
            st.subheader("Top Keywords")
            st.write(", ".join(keywords))

            structure = analyzer.detect_structure(text)
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Detected Headings")
                st.write("\n".join(f"- {h}" for h in structure["headings"]) or "None detected")
            with c2:
                st.subheader("Detected Bullet Points")
                st.write("\n".join(structure["bullets"][:10]) or "None detected")


# ==================================================================== #
# ASK QUESTIONS
# ==================================================================== #
elif page == "💬 Ask Questions":
    st.title("💬 Ask Questions About Your Documents")
    stats = database.get_dashboard_stats()
    if stats["total_documents"] == 0:
        st.info("Upload a document first, then come back and ask away.")
    else:
        question = st.text_input(
            "Ask anything about your uploaded documents",
            placeholder="e.g. What are the key business requirements?",
        )
        if st.button("Ask", type="primary") and question.strip():
            engine = get_qa_engine()
            with st.spinner("Searching documents and generating answer..."):
                result = engine.answer(question)
            database.log_qa(
                st.session_state.session_id, question,
                result["answer"], result["confidence"], result["sources"],
            )

            st.subheader("Answer")
            st.write(result["answer"])
            st.caption(f"Confidence: {result['confidence']:.0%}")

            if result["sources"]:
                st.subheader("Sources")
                for s in result["sources"]:
                    with st.expander(f"📄 {s['document_name']} — page {s['page_number']} (similarity {s['similarity']:.0%})"):
                        st.write(s["excerpt"] + "...")

        st.divider()
        st.caption("Example questions:")
        st.caption("• What is this document about?  • What risks are mentioned?  "
                    "• What are the deadlines?  • Who is responsible?")


# ==================================================================== #
# AI INSIGHTS
# ==================================================================== #
elif page == "🧠 AI Insights":
    st.title("🧠 AI Insights")
    docs = database.list_documents()
    if not docs:
        st.info("No documents uploaded yet.")
    else:
        names = [d["file_name"] for d in docs]
        choice = st.selectbox("Select a document", names)
        text = st.session_state.doc_texts.get(choice)
        if not text:
            st.warning("This document's cached text isn't available in this session. Re-upload it to regenerate insights.")
        else:
            entities = analyzer.extract_entities(text)
            st.subheader("Named Entities")
            c1, c2, c3 = st.columns(3)
            c1.markdown("**People**\n" + "\n".join(f"- {p}" for p in entities["PERSON"]) or "None")
            c2.markdown("**Organizations**\n" + "\n".join(f"- {o}" for o in entities["ORG"]) or "None")
            c3.markdown("**Locations**\n" + "\n".join(f"- {g}" for g in entities["GPE"]) or "None")
            c4, c5 = st.columns(2)
            c4.markdown("**Dates**\n" + "\n".join(f"- {d}" for d in entities["DATE"]) or "None")
            c5.markdown("**Monetary values**\n" + "\n".join(f"- {m}" for m in entities["MONEY"]) or "None")

            st.divider()
            if config.USE_LLM_ANSWERS:
                if st.button("Generate deep AI insights (summary, risks, action items...)"):
                    with st.spinner("Analyzing with Claude..."):
                        insights = analyzer.llm_document_insights(
                            text, config.ANTHROPIC_API_KEY, config.ANTHROPIC_MODEL
                        )
                    for section, content in insights.items():
                        st.subheader(section.title())
                        st.write(content.strip())
            else:
                st.info(
                    "Set the `ANTHROPIC_API_KEY` environment variable to unlock deep "
                    "AI insights: executive summary, risks, action items, requirements, "
                    "and assumptions, generated by Claude."
                )


# ==================================================================== #
# SEARCH HISTORY
# ==================================================================== #
elif page == "🕘 Search History":
    st.title("🕘 Search History")
    history = database.get_history(session_id=st.session_state.session_id)
    if not history:
        st.info("No questions asked yet in this session.")
    else:
        for h in history:
            with st.expander(f"❓ {h['question']}  ·  {h['timestamp'][:19].replace('T', ' ')}"):
                st.write(h["answer"])
                st.caption(f"Confidence: {h['confidence']:.0%}")


# ==================================================================== #
# ANALYTICS DASHBOARD
# ==================================================================== #
elif page == "📊 Analytics Dashboard":
    st.title("📊 Analytics Dashboard")
    stats = database.get_dashboard_stats()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Documents", stats["total_documents"])
    c2.metric("Total Pages", stats["total_pages"])
    c3.metric("Total Words", f"{stats['total_words']:,}")
    c4.metric("Total Processing Time", f"{stats['total_processing_seconds']}s")

    c5, c6 = st.columns(2)
    c5.metric("Questions Asked", stats["total_questions"])
    c6.metric("Avg. Answer Confidence", f"{stats['average_confidence']:.0%}")

    docs = database.list_documents()
    if docs:
        import pandas as pd
        st.divider()
        st.subheader("Documents by size")
        df = pd.DataFrame(docs)[["file_name", "num_pages", "num_words", "num_chunks"]]
        st.bar_chart(df.set_index("file_name")["num_words"])
        st.dataframe(df, use_container_width=True)

    history = database.get_history(limit=500)
    if history:
        st.divider()
        st.subheader("Most Frequently Asked Questions")
        import pandas as pd
        from collections import Counter
        common = Counter(h["question"].strip().lower() for h in history).most_common(10)
        st.table(pd.DataFrame(common, columns=["Question", "Times asked"]))


# ==================================================================== #
# SETTINGS
# ==================================================================== #
elif page == "⚙️ Settings":
    st.title("⚙️ Settings")
    st.markdown("Current configuration (set via environment variables, see `README.md`):")
    st.code(
        f"""EMBEDDING_MODEL_NAME = {config.EMBEDDING_MODEL_NAME}
CHUNK_SIZE            = {config.CHUNK_SIZE}
CHUNK_OVERLAP         = {config.CHUNK_OVERLAP}
TOP_K_RESULTS         = {config.TOP_K_RESULTS}
MIN_SIMILARITY_SCORE  = {config.MIN_SIMILARITY_SCORE}
ANTHROPIC_MODEL       = {config.ANTHROPIC_MODEL}
USE_LLM_ANSWERS       = {config.USE_LLM_ANSWERS}
OCR_LANGUAGE          = {config.OCR_LANGUAGE}
VECTOR_DB_DIR         = {config.VECTOR_DB_DIR}
SQLITE_DB_PATH        = {config.SQLITE_DB_PATH}
""",
        language="bash",
    )
    st.caption(
        "To change these, set environment variables before launching "
        "(e.g. `export CHUNK_SIZE=1000`) and restart the app."
    )
