"""
query_service.py — The RAG Query Engine

This is the THIRD step in the RAG pipeline.

What happens here:
1. User asks a question (in German or English)
2. Question gets converted to a vector using the same embedding model
3. ChromaDB finds the top-k most similar chunks from our PDFs
4. Those chunks + the question are sent to Groq LLM
5. LLM answers based ONLY on the retrieved chunks
6. We return the answer AND the source chunks (for transparency)

Phase 3 upgrades:
- Prompt template hardened to reduce hallucinations
- ask_question() now returns sources alongside the answer
- Added metadata filtering: search within a specific document
- Added get_relevant_sources() helper for the Streamlit UI
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Groq LLM via LangChain — fast inference, free tier available
from langchain_groq import ChatGroq

# ChromaDB vector store
from langchain_chroma import Chroma

# LangChain prompt template — structures what we send to the LLM
from langchain_core.prompts import ChatPromptTemplate

# StrOutputParser — extracts plain text string from the LLM's response object
from langchain_core.output_parsers import StrOutputParser

# RunnablePassthrough — passes input through a chain step unchanged
from langchain_core.runnables import RunnablePassthrough

# Our embedding loader from embeddings.py
from embeddings import load_vector_store

# Load .env so GROQ_API_KEY is available via os.getenv()
load_dotenv()


# ── Constants ──────────────────────────────────────────────────────────────────

LLM_MODEL = "llama-3.1-8b-instant"   # Free and fast on Groq; change here to upgrade

# How many chunks to retrieve per question
# 4 gives slightly more context than 3 without hitting token limits
RETRIEVAL_K = 4


# ── Prompt Template ────────────────────────────────────────────────────────────

# This is the most important part of a RAG system after retrieval quality.
# A well-structured prompt prevents the LLM from:
#   - Making up facts not in the context (hallucination)
#   - Mixing its training knowledge with document knowledge
#   - Answering in the wrong language

RAG_PROMPT = ChatPromptTemplate.from_template("""
You are SMEDocAssist, a precise document assistant for German small and medium enterprises.

Your rules:
1. Answer ONLY using information from the provided context below.
2. If the answer is not in the context, respond exactly with:
   "Diese Information ist im Dokument nicht vorhanden." (if question is German)
   "This information is not available in the document." (if question is English)
3. Do NOT use your general knowledge — only the context.
4. Answer in the same language as the question.
5. Be concise and factual. No preamble like "Based on the context..."

---
Context from document:
{context}
---

Question: {question}

Answer:""")


# ── LLM Initialization ─────────────────────────────────────────────────────────

def get_llm() -> ChatGroq:
    """
    Returns an initialized Groq LLM.

    temperature=0.0 means fully deterministic — same question always gets
    the same answer. Important for a business document assistant where
    consistency and accuracy matter more than creativity.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not found. "
            "Make sure your .env file exists and contains GROQ_API_KEY=your_key_here"
        )

    return ChatGroq(
        model=LLM_MODEL,
        api_key=api_key,
        temperature=0.0    # 0 = deterministic, no randomness
    )


# ── RAG Chain ──────────────────────────────────────────────────────────────────

def build_rag_chain(vector_store: Chroma):
    """
    Builds the LangChain RAG chain:
        question → retriever → prompt → LLM → plain text answer

    This chain handles answer generation only.
    For the source documents, use get_relevant_sources() separately.

    Args:
        vector_store: Loaded Chroma vector store from embeddings.py

    Returns:
        A LangChain Runnable that takes a question string and returns an answer string
    """

    # Retriever: wraps ChromaDB so LangChain can use it in a chain
    # search_type="similarity" = cosine similarity (default)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVAL_K}
    )

    def format_docs(docs):
        """
        Joins retrieved chunks into a single string for the prompt.
        We add a separator so the LLM can distinguish between chunks.
        """
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    # The pipe operator (|) chains components left to right:
    # 1. {"context": ..., "question": ...} builds the dict the prompt needs
    # 2. retriever | format_docs: fetches top-k chunks, joins them into a string
    # 3. RunnablePassthrough(): passes the question through unchanged
    # 4. RAG_PROMPT: fills in {context} and {question} placeholders
    # 5. get_llm(): sends the filled prompt to Groq, gets a response object
    # 6. StrOutputParser(): extracts just the text string from the response
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | RAG_PROMPT
        | get_llm()
        | StrOutputParser()
    )

    return rag_chain


# ── Source Retrieval ───────────────────────────────────────────────────────────

def get_relevant_sources(question: str, vector_store: Chroma) -> list[dict]:
    """
    Retrieves the top-k chunks most relevant to the question, with metadata.

    We separate this from the RAG chain because LangChain's chain returns
    only the final answer string — it doesn't expose intermediate results.
    We call ChromaDB directly here to get the source documents.

    Args:
        question: The user's question
        vector_store: Loaded Chroma vector store

    Returns:
        List of dicts, each with:
            - 'content': the chunk text
            - 'source': filename (e.g. "bundeshaushalt.pdf")
            - 'page': page number (int)
    """
    docs = vector_store.similarity_search(question, k=RETRIEVAL_K)

    sources = []
    for doc in docs:
        sources.append({
            "content": doc.page_content,
            "source": Path(doc.metadata.get("source", "unknown")).name,
            "page": doc.metadata.get("page", "unknown")
        })

    return sources


def get_relevant_sources_filtered(
    question: str,
    vector_store: Chroma,
    filename: str
) -> list[dict]:
    """
    Same as get_relevant_sources() but filters to a specific PDF file.

    This is metadata filtering — instead of searching all documents,
    we restrict ChromaDB to only return chunks from one specific file.

    Use case: user uploads multiple documents and wants to query just one.

    Args:
        question: The user's question
        vector_store: Loaded Chroma vector store
        filename: The PDF filename to filter by (e.g. "bundeshaushalt.pdf")

    Returns:
        Same format as get_relevant_sources()
    """
    # ChromaDB's 'where' filter matches against chunk metadata
    # 'source' metadata was set by LangChain's PDF loader in ingest.py
    # We use $contains because the stored path may be absolute
    docs = vector_store.similarity_search(
        question,
        k=RETRIEVAL_K,
        filter={"source": {"$contains": filename}}
    )

    sources = []
    for doc in docs:
        sources.append({
            "content": doc.page_content,
            "source": Path(doc.metadata.get("source", "unknown")).name,
            "page": doc.metadata.get("page", "unknown")
        })

    return sources


# ── Main answer function ───────────────────────────────────────────────────────

def ask_question(
    question: str,
    rag_chain,
    vector_store: Chroma
) -> dict:
    """
    Ask a question and get back the answer plus source citations.

    This is the function your Streamlit app will call.

    Args:
        question: User's question (German or English)
        rag_chain: Built by build_rag_chain()
        vector_store: Loaded Chroma vector store (needed for source lookup)

    Returns:
        A dict with:
            - 'answer': the LLM's response (str)
            - 'sources': list of source chunk dicts (list)
    """

    # Run the RAG chain to get the answer
    answer = rag_chain.invoke(question)

    # Separately fetch the source chunks for citation display
    sources = get_relevant_sources(question, vector_store)

    return {
        "answer": answer,
        "sources": sources
    }


# ── Test block ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=== SMEDocAssist Query Service — Phase 3 ===\n")

    # Load vector store (must have run embeddings.py first)
    store = load_vector_store()

    # Build the RAG chain
    chain = build_rag_chain(store)

    # Test questions — German and English mixed
    test_questions = [
        "Was sind die Steuereinnahmen im Februar 2026?",
        "What is the Bundeshaushalt deficit?",
        "Wie hoch sind die Ausgaben des Bundes?",
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        result = ask_question(question, chain, store)

        print(f"❓ Question: {question}")
        print(f"\n✅ Answer:\n{result['answer']}")

        print(f"\n📎 Sources ({len(result['sources'])} chunks retrieved):")
        for i, src in enumerate(result['sources']):
            print(f"   {i+1}. {src['source']} — page {src['page']}")
            print(f"      Preview: {src['content'][:120]}...")