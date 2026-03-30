"""
app_v2.py — SMEDocAssist with PDF Upload Feature

Improvements over v1:
- Users can upload ANY PDF directly in the UI
- Automatically re-embeds the new document
- Handles case where no default PDF exists (HuggingFace deployment)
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

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Upload any German or English business document"
    )

    if uploaded_file:
        st.success(f"✅ Loaded: {uploaded_file.name}")
    else:
        st.info("No document loaded. Please upload a PDF to get started.")

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.current_doc = None
        st.rerun()

    st.divider()
    st.markdown("**How it works:**")
    st.markdown("""
    1. Upload a PDF using the button above
    2. Ask questions in any language
    3. AI finds relevant chunks
    4. Groq LLM generates the answer
    """)

    st.divider()
    st.markdown("**Tech Stack:**")
    st.markdown("""
    - 🦙 LLM: Llama 3.1 (Groq)
    - 🔢 Embeddings: multilingual-MiniLM
    - 🗄️ Vector DB: ChromaDB
    - 🔗 Framework: LangChain
    """)


# ── Build RAG chain from uploaded file ────────────────────────────────────────
@st.cache_resource(show_spinner="📄 Processing document...", hash_funcs={})
def get_rag_chain_from_upload(file_name: str, file_bytes: bytes):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / file_name
        tmp_path.write_bytes(file_bytes)
        store = rebuild_store(tmp_dir)
    chain = build_rag_chain(store)
    return chain, store


# ── Determine current state ────────────────────────────────────────────────────
if uploaded_file:
    # User uploaded a file — use it
    rag_chain, vector_store = get_rag_chain_from_upload(
        uploaded_file.name,
        uploaded_file.getvalue()
    )
    current_doc = uploaded_file.name
else:
    # No file uploaded — check if default exists
    default_pdf = Path(__file__).parent.parent / "data" / "raw" / "sample_german_doc.pdf"

    if default_pdf.exists():
        @st.cache_resource(show_spinner="📄 Loading default document...")
        def get_default_chain():
            chroma_path = Path(__file__).parent.parent / "chroma_db"
            if chroma_path.exists():
                store = load_vector_store()
            else:
                store = rebuild_store(str(default_pdf.parent))
            chain = build_rag_chain(store)
            return chain, store
        rag_chain, vector_store = get_default_chain()
        current_doc = "sample_german_doc.pdf"
    else:
        # No PDF at all — ask user to upload
        rag_chain = None
        vector_store = None
        current_doc = None


# ── Initialize chat history ────────────────────────────────────────────────────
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
            "content": "👋 Hello! I'm SMEDocAssist v2. Please **upload a PDF** using the sidebar to get started!"
        })


# ── Display chat history ───────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ── Stop here if no document loaded ───────────────────────────────────────────
if rag_chain is None:
    st.warning("👆 Upload a PDF document using the sidebar to start asking questions!")
    st.stop()


# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about the document..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching document..."):
            try:
                answer = rag_chain.invoke(prompt)
                source_docs = vector_store.similarity_search(prompt, k=3)

                st.markdown(answer)

                with st.expander("📚 View source chunks used"):
                    for i, doc in enumerate(source_docs):
                        st.markdown(f"**Chunk {i+1}** — `{doc.metadata['source']}`")
                        st.text(doc.page_content[:300] + "...")
                        if i < len(source_docs) - 1:
                            st.divider()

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