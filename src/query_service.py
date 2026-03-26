"""
query_service.py — The RAG Query Engine

This is the THIRD step in the RAG pipeline.

What happens here:
1. User asks a question
2. Question gets converted to a vector (embedding)
3. ChromaDB finds the 3 most similar chunks from our PDF
4. Those chunks + the question are sent to Groq LLM
5. LLM answers based ONLY on the retrieved chunks

This is the core of RAG — Retrieval Augmented Generation.
Retrieval  = finding relevant chunks from ChromaDB
Augmented  = adding those chunks as context to the prompt
Generation = LLM generates an answer from that context
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Groq LLM via LangChain
from langchain_groq import ChatGroq

# ChromaDB vector store
from langchain_chroma import Chroma

# HuggingFace embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# LangChain prompt template — structures the prompt we send to LLM
from langchain_core.prompts import ChatPromptTemplate

# LangChain output parser — extracts clean text from LLM response
from langchain_core.output_parsers import StrOutputParser

# LangChain runnables — connects components into a pipeline
from langchain_core.runnables import RunnablePassthrough

# Load API keys from .env file
load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────
CHROMA_DB_PATH = str(Path(__file__).parent.parent / "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"   # Free and fast on Groq


def load_vector_store() -> Chroma:
    """
    Loads the ChromaDB vector store we built in embeddings.py
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vector_store = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings
    )

    print(f"✅ Loaded vector store with {vector_store._collection.count()} chunks")
    return vector_store


def build_rag_chain(vector_store: Chroma):
    """
    Builds the full RAG chain:
    question → retriever → prompt → LLM → answer

    Args:
        vector_store: Our ChromaDB vector store

    Returns:
        A LangChain chain ready to answer questions
    """

    # Step 1: Create a retriever from the vector store
    # k=3 means fetch top 3 most relevant chunks for each question
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # Step 2: Define the prompt template
    # This is what gets sent to the LLM — context + question
    # The {context} and {question} placeholders get filled in at runtime
    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant for German SME (small and medium enterprise) documents.
Answer the question based ONLY on the following context from the document.
If the answer is not in the context, say "I cannot find this information in the document."
Always answer in the same language as the question.

Context from document:
{context}

Question: {question}

Answer:""")

    # Step 3: Initialize the Groq LLM
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1    # Low temperature = more factual, less creative
    )

    # Step 4: Helper function to format retrieved chunks into a single string
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Step 5: Build the chain using LangChain's pipe operator (|)
    # This connects components: input → retriever → prompt → LLM → output
    rag_chain = (
        {
            "context": retriever | format_docs,  # Retrieve chunks and format them
            "question": RunnablePassthrough()     # Pass question through unchanged
        }
        | prompt          # Fill in the prompt template
        | llm             # Send to Groq LLM
        | StrOutputParser()  # Extract clean text from response
    )

    return rag_chain


def ask_question(question: str, rag_chain) -> str:
    """
    Ask a question and get an answer from the RAG chain.

    Args:
        question: Your question in any language
        rag_chain: The chain built by build_rag_chain()

    Returns:
        The LLM's answer as a string
    """
    print(f"\n❓ Question: {question}")
    print("🔍 Searching document and generating answer...")

    answer = rag_chain.invoke(question)
    return answer


# ── Test block ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=== SMEDocAssist Query Service ===\n")

    # Load the vector store
    store = load_vector_store()

    # Build the RAG chain
    chain = build_rag_chain(store)

    # Test with a few questions — mix of German and English
    test_questions = [
        "Was sind die Steuereinnahmen im Februar 2026?",   # German
        "What is the Bundeshaushalt deficit?",              # English
        "Wie viele Briefmarken gibt das BMF heraus?",      # German
    ]

    for question in test_questions:
        answer = ask_question(question, chain)
        print(f"\n✅ Answer: {answer}")
        print("-" * 60)