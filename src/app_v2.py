"""
app_v2.py — SMEDocAssist with PDF Upload Feature

Improvements over v1:
- Users can upload ANY PDF directly in the UI
- Automatically re-embeds the new document
- Falls back to sample doc if no upload
- Shows which document is currently loaded
"""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Add src/ to Python path
sys.path.append(str(Path(__file__).parent))

from query_service import build_rag_chain, load_vector_store
from embeddings import build_vector_store as rebuild_store
from ingest import ingest_directory

load_dotenv()

# ── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SMEDocAssist v2",
    page_icon="📄",
    layout="centered"
)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📄 SMEDocAssist v2")
st.caption("Upload any PDF and ask questions about it — in German or English")
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Document")

    # PDF Upload widget
    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Upload any German or English business document"
    )

    if uploaded_file:
        st.success(f"✅ Loaded: {uploaded_file.name}")
    else:
        st.info("Using default: sample_german_doc.pdf")

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.rag_chain = None
        st.rerun()

    st.divider()
    st.markdown("**How it works:**")
    st.markdown("""
    1. Upload a PDF (or use default)
    2. Ask questions in any language
    3. AI finds relevant chunks
    4. Groq LLM generates the answer
    """)

    st.divider()
    st.markdown("**Tech Stack:**")
    st.markdown("""
    - 🦙 LLM: Llama 3.1 (Groq)
    - 🔢 Embeddings: all-MiniLM-L6-v2
    - 🗄️ Vector DB: ChromaDB
    - 🔗 Framework: LangChain
    """)


# ── Build RAG chain based on uploaded file or default ─────────────────────────
@st.cache_resource(show_spinner="📄 Processing document...", hash_funcs={})
def get_rag_chain_from_upload(file_name: str, file_bytes: bytes):
    """
    Builds a RAG chain from an uploaded PDF.
    Saves the uploaded file to a temp folder, embeds it, builds chain.

    file_name and file_bytes are used as cache key —
    so if user uploads a NEW file, it rebuilds. Same file = cached.
    """
    # Save uploaded file to a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / file_name
        tmp_path.write_bytes(file_bytes)

        # Build vector store from the temp directory
        store = rebuild_store(tmp_dir)

    chain = build_rag_chain(store)
    return chain, store


@st.cache_resource(show_spinner="📄 Loading default document...")
def get_default_rag_chain():
    """
    Loads the default pre-built vector store (sample_german_doc.pdf)
    """
    chroma_path = Path(__file__).parent.parent / "chroma_db"

    if chroma_path.exists():
        store = load_vector_store()
    else:
        raw_data_dir = Path(__file__).parent.parent / "data" / "raw"
        store = rebuild_store(str(raw_data_dir))

    chain = build_rag_chain(store)
    return chain, store


# ── Get the right chain based on whether a file was uploaded ──────────────────
if uploaded_file:
    rag_chain, vector_store = get_rag_chain_from_upload(
        uploaded_file.name,
        uploaded_file.getvalue()
    )
    current_doc = uploaded_file.name
else:
    # Check if default PDF exists
    default_pdf = Path(__file__).parent.parent / "data" / "raw" / "sample_german_doc.pdf"
    if default_pdf.exists():
        rag_chain, vector_store = get_default_rag_chain()
        current_doc = "sample_german_doc.pdf"
    else:
        # No PDF available — ask user to upload
        rag_chain = None
        vector_store = None
        current_doc = None


# ── Initialize chat history ────────────────────────────────────────────────────
# Reset chat when document changes
if "current_doc" not in st.session_state:
    st.session_state.current_doc = None

if st.session_state.current_doc != current_doc:
    st.session_state.current_doc = current_doc
    st.session_state.messages = []
    if current_doc:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"👋 Hello! I'm SMEDocAssist v2. I'm ready to answer questions about **{current_doc}** — in German or English!"
        })
    else:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "👋 Hello! I'm SMEDocAssist v2. Please upload a PDF document using the sidebar to get started!"
        })


# ── Display chat history ───────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ── Chat input ─────────────────────────────────────────────────────────────────
if rag_chain is None:
    st.warning("👆 Please upload a PDF document using the sidebar to get started!")
    st.stop()

if prompt := st.chat_input("Ask a question about the document..."):

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching document..."):
            try:
                # Get answer from RAG chain
                answer = rag_chain.invoke(prompt)

                # Get source chunks for transparency
                source_docs = vector_store.similarity_search(prompt, k=3)

                # Display answer
                st.markdown(answer)

                # Show source chunks
                with st.expander("📚 View source chunks used"):
                    for i, doc in enumerate(source_docs):
                        st.markdown(f"**Chunk {i+1}** — `{doc.metadata['source']}`")
                        st.text(doc.page_content[:300] + "...")
                        if i < len(source_docs) - 1:
                            st.divider()

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })