"""
ingest.py — Document Loading and Chunking

This is the FIRST step in the RAG pipeline.
It reads PDF files from disk, splits them into smaller chunks,
and returns those chunks so they can be embedded later.

Why chunking? LLMs have a context window limit. You can't send
a 50-page PDF to an LLM all at once. Instead, you split it into
small pieces, embed each piece, and only retrieve the relevant ones.
"""

import os
from pathlib import Path  # Better than os.path for file handling in Python 3

# PyMuPDF is imported as 'fitz' — this is the standard way
# It's faster and more accurate than pypdf for text extraction
import fitz  # pip install pymupdf

# LangChain's text splitter — handles the chunking logic for us
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangChain's document format — a simple wrapper around text + metadata
# Every chunk becomes a Document object: { page_content: "...", metadata: {...} }
from langchain_core.documents import Document

def load_pdf(file_path: str) -> str:
    """
    Reads a PDF file and returns all its text as a single string.

    Args:
        file_path: Full path to the PDF file

    Returns:
        A single string containing all text from all pages
    """
    # Open the PDF with PyMuPDF
    doc = fitz.open(file_path)

    full_text = ""  # We'll accumulate text here

    for page_num in range(len(doc)):          # Loop through every page
        page = doc.load_page(page_num)        # Load the page
        text = page.get_text("text")          # Extract plain text from page
        full_text += f"\n--- Page {page_num + 1} ---\n"  # Add page marker
        full_text += text                     # Append the page text

    doc.close()  # Always close the file when done
    return full_text


def split_text_into_chunks(text: str, source_filename: str) -> list[Document]:
    """
    Splits a large text string into smaller overlapping chunks.
    Returns a list of LangChain Document objects.

    Args:
        text:            The full text string extracted from a PDF
        source_filename: The name of the PDF (stored as metadata)

    Returns:
        A list of Document objects, each containing one chunk
    """
    # RecursiveCharacterTextSplitter tries to split at paragraph breaks first,
    # then sentences, then words — smarter than splitting every N characters
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       # Each chunk is at most 500 characters
        chunk_overlap=50,     # 50 characters overlap between consecutive chunks
                              # so context isn't lost at chunk boundaries
        length_function=len,  # Use character count for simplicity
    )

    # Split the text — returns a list of raw strings
    raw_chunks = splitter.split_text(text)

    # Wrap each string in a LangChain Document object
    # metadata stores WHERE the chunk came from — important for citations later
    documents = [
        Document(
            page_content=chunk,
            metadata={"source": source_filename}  # Track the source file
        )
        for chunk in raw_chunks
    ]

    return documents


def ingest_directory(data_dir: str) -> list[Document]:
    """
    Loads ALL PDF files from a directory and returns all chunks combined.
    This is the main function you'll call from other parts of the project.

    Args:
        data_dir: Path to the folder containing PDF files (e.g., "data/raw")

    Returns:
        A flat list of all Document chunks from all PDFs in the folder
    """
    data_path = Path(data_dir)

    # Find all PDF files in the directory
    pdf_files = list(data_path.glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️  No PDF files found in: {data_dir}")
        return []

    all_documents = []  # Collect chunks from all PDFs here

    for pdf_file in pdf_files:
        print(f"📄 Loading: {pdf_file.name}")

        # Step 1: Extract text from the PDF
        raw_text = load_pdf(str(pdf_file))

        # Step 2: Split into chunks
        chunks = split_text_into_chunks(raw_text, source_filename=pdf_file.name)

        print(f"   ✅ Created {len(chunks)} chunks from {pdf_file.name}")
        all_documents.extend(chunks)  # Add chunks to the master list

    print(f"\n✅ Total chunks across all PDFs: {len(all_documents)}")
    return all_documents


# This block only runs when you execute this file directly
# It's a quick test so you can verify ingestion works
if __name__ == "__main__":
    # Build the path to data/raw relative to this file's location
    project_root = Path(__file__).parent.parent
    raw_data_dir = project_root / "data" / "raw"

    print(f"Looking for PDFs in: {raw_data_dir}\n")

    # Run the ingestion
    docs = ingest_directory(str(raw_data_dir))

    # Print the first chunk to visually verify it worked
    if docs:
        print("\n--- First chunk preview ---")
        print(f"Source: {docs[0].metadata['source']}")
        print(f"Content:\n{docs[0].page_content[:300]}...")