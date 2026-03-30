"""
app_v2.py — SMEDocAssist with PDF Upload Feature
"""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent))

from query_service import build_rag_chain
from embeddings import build_vector_store as rebuild_store

load_dotenv()

st.set_page_config(page_title="SMEDocAssist v2", page_icon="📄", layout="centered")
st.title("📄 SMEDocAssist v2")
st.caption("Upload any PDF and ask questions about it — in German or English")
st.divider()

with st.sidebar:
    st.header("📂 Document")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_file:
        st.success(f"✅ Loaded: {uploaded_file.name}")
    else:
        st.info("No document loaded. Please upload a PDF to get started.")
    st.divider()
    if st.button("🗑️ Clear Chat"):
        for key in ["messages", "current_doc", "rag_chain", "vector_store"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Upload a PDF\n2. Ask questions in any language\n3. AI finds relevant chunks\n4. Groq LLM answers")
    st.divider()
    st.markdown("**Tech Stack:**\n- 🦙 Llama 3.1 (Groq)\n- 🔢 multilingual-MiniLM\n- 🗄️ ChromaDB\n- 🔗 LangChain")

# ── Initialize session state ───────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_doc" not in st.session_state:
    st.session_state.current_doc = None
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# ── No file uploaded — show welcome and stop ───────────────────────────────────
if not uploaded_file:
    st.chat_message("assistant").markdown(
        "👋 Hello! I'm SMEDocAssist v2. Please **upload a PDF** using the sidebar to get started!"
    )
    st.warning("👆 Upload a PDF document using the sidebar to start asking questions!")
    st.stop()

# ── Process uploaded file if it's new ─────────────────────────────────────────
if st.session_state.current_doc != uploaded_file.name:
    with st.spinner("📄 Processing your PDF... this takes ~30 seconds"):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / uploaded_file.name
            tmp_path.write_bytes(uploaded_file.getvalue())
            store = rebuild_store(tmp_dir)
        chain = build_rag_chain(store)
        st.session_state.rag_chain = chain
        st.session_state.vector_store = store
        st.session_state.current_doc = uploaded_file.name
        st.session_state.messages = [{
            "role": "assistant",
            "content": f"👋 Document **{uploaded_file.name}** loaded! Ask me anything — in German or English!"
        }]
        st.rerun()

# ── Display chat history ───────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about the document..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching document..."):
            try:
                answer = st.session_state.rag_chain.invoke(prompt)
                source_docs = st.session_state.vector_store.similarity_search(prompt, k=3)
                st.markdown(answer)
                with st.expander("📚 View source chunks used"):
                    for i, doc in enumerate(source_docs):
                        st.markdown(f"**Chunk {i+1}** — `{doc.metadata['source']}`")
                        st.text(doc.page_content[:300] + "...")
                        if i < len(source_docs) - 1:
                            st.divider()
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})