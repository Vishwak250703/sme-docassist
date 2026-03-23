import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load API keys from .env file
load_dotenv()

# Test Groq connection
print("Testing Groq connection...")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

response = llm.invoke("Say hello in one sentence.")
print("✅ Groq working! Response:", response.content)

from langchain_huggingface import HuggingFaceEmbeddings

# Test HuggingFace connection
print("\nTesting HuggingFace embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

test_text = "This is a test sentence."
result = embeddings.embed_query(test_text)

print(f"✅ HuggingFace working! Embedding size: {len(result)}")