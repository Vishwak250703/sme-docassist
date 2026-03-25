"""
embeddings.py — Converting Chunks into Vectors and Storing in ChromaDB

This is the SECOND step in the RAG pipeline.

What happens here:
1. We take the 212 chunks from ingest.py
2. Convert each chunk into a list of 384 numbers (an "embedding")
3. Store all those embeddings in ChromaDB (our local vector database)

Why? So later when you ask a question, we can convert your question
into numbers too, and find which chunks have the CLOSEST numbers
= most similar meaning. That's how RAG retrieves relevant context.
"""

from pathlib import Path

# HuggingFace embeddings — converts text to vectors locally (no API cost)
from langchain_huggingface import HuggingFaceEmbeddings

# ChromaDB integration via LangChain
from langchain_chroma import Chroma

# Our own ingest function from Step 1
from ingest import ingest_directory


# Path where ChromaDB will save its data on disk
CHROMA_DB_PATH = str(Path(__file__).parent.parent / "chroma_db")

# The embedding model we tested earlier — free, runs locally
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_vector_store(data_dir: str) -> Chroma:
    """
    Loads PDFs, creates embeddings, stores them in ChromaDB.
    """
    # Step 1: Load and chunk the PDFs using our ingest.py
    print("📄 Step 1: Loading and chunking PDFs...")
    documents = ingest_directory(data_dir)

    if not documents:
        raise ValueError("No documents found. Check your data/raw folder.")

    # Step 2: Load the embedding model
    print("\n🔢 Step 2: Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Step 3: Create ChromaDB vector store from documents
    print("\n💾 Step 3: Creating ChromaDB vector store...")
    print(f"   Storing at: {CHROMA_DB_PATH}")

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH
    )

    print(f"\n✅ Vector store created with {vector_store._collection.count()} chunks!")
    return vector_store


def load_vector_store() -> Chroma:
    """
    Loads an existing ChromaDB vector store from disk.
    Use this after first run so you don't re-embed every time.
    """
    print("📂 Loading existing vector store from disk...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vector_store = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings
    )

    print(f"✅ Loaded vector store with {vector_store._collection.count()} chunks!")
    return vector_store


# Quick test — run this file directly to build the vector store
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    raw_data_dir = project_root / "data" / "raw"

    print("=== Building Vector Store ===\n")
    store = build_vector_store(str(raw_data_dir))

    # Test: search for something in the document
    print("\n=== Testing Similarity Search ===")
    query = "Bundeshaushalt Einnahmen"
    results = store.similarity_search(query, k=3)

    print(f"\nTop 3 chunks matching: '{query}'\n")
    for i, doc in enumerate(results):
        print(f"--- Result {i+1} ---")
        print(f"Source: {doc.metadata['source']}")
        print(f"Content: {doc.page_content[:200]}...")
        print()