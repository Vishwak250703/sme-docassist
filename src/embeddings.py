"""
embeddings.py — Converting Chunks into Vectors and Storing in ChromaDB

This is the SECOND step in the RAG pipeline.

What happens here:
1. We take the chunks produced by ingest.py
2. Convert each chunk into a vector (list of numbers) using a multilingual model
3. Store all those vectors in ChromaDB (our local vector database)

Phase 3 upgrade: switched from all-MiniLM-L6-v2 (English-optimized) to
paraphrase-multilingual-MiniLM-L12-v2, which was trained on 50+ languages
including German. Same speed, much better German retrieval quality.

IMPORTANT: If you change EMBEDDING_MODEL, you MUST delete chroma_db/ and rebuild.
Embeddings from different models cannot be mixed — they live in different
mathematical spaces and comparisons between them are meaningless.
"""

from pathlib import Path

# HuggingFaceEmbeddings: runs the embedding model locally — no API cost
from langchain_huggingface import HuggingFaceEmbeddings

# Chroma: our vector database, stores and searches embeddings on disk
from langchain_chroma import Chroma

# Our own ingest function from Step 1
from ingest import ingest_directory


# ── Constants ──────────────────────────────────────────────────────────────────

# Where ChromaDB saves its data on disk (outside src/ so it's not in version control)
CHROMA_DB_PATH = str(Path(__file__).parent.parent / "chroma_db")

# Phase 3 upgrade: multilingual model — strong on German, French, Spanish, and 47 more
# Produces 384-dimensional vectors, runs fast on CPU
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ── Core Functions ─────────────────────────────────────────────────────────────

def get_embedding_function() -> HuggingFaceEmbeddings:
    """
    Returns the embedding model as a reusable object.

    We extract this into its own function so both build_vector_store()
    and load_vector_store() use exactly the same model config.
    Consistency matters — if build used model A and load used model B,
    your searches would silently return wrong results.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},        # Use CPU — no GPU required
        encode_kwargs={"normalize_embeddings": True}  # Normalize for cosine similarity
    )


def build_vector_store(data_dir: str) -> Chroma:
    """
    Loads PDFs, creates embeddings, stores them in ChromaDB.

    Call this once to build the database. After that, use load_vector_store().
    Re-running this on an existing chroma_db/ will add duplicates — always
    delete chroma_db/ before rebuilding.

    Args:
        data_dir: Path to the folder containing your PDF files

    Returns:
        A Chroma vector store object ready for similarity search
    """

    # Step 1: Load and chunk the PDFs using ingest.py
    print("📄 Step 1: Loading and chunking PDFs...")
    documents = ingest_directory(data_dir)

    if not documents:
        raise ValueError(
            f"No documents found in '{data_dir}'.\n"
            "Check that your data/raw/ folder contains PDF files."
        )

    print(f"   Found {len(documents)} chunks across all PDFs.")

    # Step 2: Load the embedding model
    # First run: downloads the model (~120MB) from HuggingFace — takes a minute
    # Subsequent runs: loads from local cache — fast
    print("\n🔢 Step 2: Loading multilingual embedding model...")
    print(f"   Model: {EMBEDDING_MODEL}")
    embeddings = get_embedding_function()

    # Step 3: Embed all chunks and store in ChromaDB
    # This is the slow step — embedding 200+ chunks takes 30-60 seconds on CPU
    print("\n💾 Step 3: Embedding chunks and saving to ChromaDB...")
    print(f"   Saving to: {CHROMA_DB_PATH}")

    vector_store = Chroma.from_documents(
        documents=documents,        # Our chunked PDFs with metadata
        embedding=embeddings,       # The model that converts text → vectors
        persist_directory=CHROMA_DB_PATH  # Save to disk so we don't re-embed every run
    )

    chunk_count = vector_store._collection.count()
    print(f"\n✅ Vector store built successfully with {chunk_count} chunks!")
    print(f"   Run load_vector_store() in future sessions — no need to re-embed.")

    return vector_store


def load_vector_store() -> Chroma:
    """
    Loads an existing ChromaDB vector store from disk.

    Use this on every run AFTER the first build. It reads the saved vectors
    directly — no PDF processing, no embedding computation. Very fast.

    Returns:
        A Chroma vector store object ready for similarity search

    Raises:
        FileNotFoundError if chroma_db/ doesn't exist yet (run build first)
    """

    if not Path(CHROMA_DB_PATH).exists():
        raise FileNotFoundError(
            f"No vector store found at '{CHROMA_DB_PATH}'.\n"
            "Run build_vector_store() first to create it."
        )

    print("📂 Loading existing vector store from disk...")
    embeddings = get_embedding_function()

    vector_store = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings
    )

    chunk_count = vector_store._collection.count()
    print(f"✅ Loaded vector store — {chunk_count} chunks ready for search.")

    return vector_store


# ── Quick test — run this file directly to rebuild the vector store ─────────────
if __name__ == "__main__":

    project_root = Path(__file__).parent.parent
    raw_data_dir = project_root / "data" / "raw"

    print("=== Building Vector Store (Phase 3) ===\n")
    print("⚠️  Make sure you deleted chroma_db/ before running this!\n")

    store = build_vector_store(str(raw_data_dir))

    # Test: run a German query and print top 3 matching chunks
    print("\n=== Multilingual Similarity Search Test ===")
    test_queries = [
        "Bundeshaushalt Einnahmen",          # German: federal budget revenue
        "What are the tax revenues?",         # English: same concept
    ]

    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        results = store.similarity_search(query, k=3)

        for i, doc in enumerate(results):
            # metadata contains 'source' (filename) and 'page' (page number)
            # — these were added automatically by LangChain's PDF loader in ingest.py
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            print(f"   Result {i+1}: {Path(source).name} — page {page}")
            print(f"   Preview: {doc.page_content[:150]}...")