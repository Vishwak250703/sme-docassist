"""
app.py — Streamlit Chat Interface for SMEDocAssist

This is the FINAL step — the UI layer.

It wraps query_service.py in a clean chat interface.
Users can ask questions and get answers from the German PDF.
"""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Add src/ to Python path so we can import our own modules
sys.path.append(str(Path(__file__).parent))

from query_service import load_vector_store, build_rag_chain, ask_question
from embeddings import build_vector_store as rebuild_store

# Load API keys from .env
load_dotenv()

# ── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SMEDocAssist",
    page_icon="📄",
    layout="centered"
)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📄 SMEDocAssist")
st.caption("RAG-powered document assistant for German SME documents")
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    st.markdown("**Current Document:**")
    st.info("sample_german_doc.pdf\n\n(Monatsbericht BMF März 2026)")

    st.divider()

    st.markdown("**How it works:**")
    st.markdown("""
    1. Your question is converted to a vector
    2. ChromaDB finds the 3 most relevant chunks
    3. Groq LLM answers based on those chunks
    4. Source chunks are shown below the answer
    """)

    st.divider()
    st.markdown("**Tech Stack:**")
    st.markdown("""
    - 🦙 LLM: Llama 3.1 (Groq)
    - 🔢 Embeddings: all-MiniLM-L6-v2
    - 🗄️ Vector DB: ChromaDB
    - 🔗 Framework: LangChain
    """)


# ── Load RAG chain (cached so it only loads once) ──────────────────────────────
@st.cache_resource(show_spinner="Loading document and building RAG chain...")
def get_rag_chain():
    """
    Loads the vector store and builds the RAG chain.
    @st.cache_resource means this only runs ONCE — not on every interaction.
    Streamlit caches the result and reuses it.
    """
    chroma_path = Path(__file__).parent.parent / "chroma_db"

    if chroma_path.exists():
        # Vector store already built — just load it
        store = load_vector_store()
    else:
        # First run — build the vector store from scratch
        raw_data_dir = Path(__file__).parent.parent / "data" / "raw"
        store = rebuild_store(str(raw_data_dir))

    chain = build_rag_chain(store)
    return chain


# ── Initialize chat history in session state ───────────────────────────────────
# st.session_state persists data across Streamlit reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

    # Add a welcome message
    st.session_state.messages.append({
        "role": "assistant",
        "content": "👋 Hello! I'm SMEDocAssist. Ask me anything about the **BMF Monatsbericht März 2026** — in German or English!"
    })


# ── Display chat history ───────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about the document..."):

    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching document..."):

            try:
                # Load RAG chain (cached)
                chain = get_rag_chain()

                # Get the answer
                answer = chain.invoke(prompt)

                # Also get the source chunks for transparency
                store = load_vector_store()
                source_docs = store.similarity_search(prompt, k=3)

                # Display the answer
                st.markdown(answer)

                # Show source chunks in an expander
                with st.expander("📚 View source chunks used"):
                    for i, doc in enumerate(source_docs):
                        st.markdown(f"**Chunk {i+1}** — `{doc.metadata['source']}`")
                        st.text(doc.page_content[:300] + "...")
                        if i < len(source_docs) - 1:
                            st.divider()

                # Save to chat history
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