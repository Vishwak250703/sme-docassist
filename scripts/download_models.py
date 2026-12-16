"""Pre-download models at Docker build time so the first user doesn't wait for them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

from config import settings  # noqa: E402

SentenceTransformer(settings.embedding_model, device="cpu")
CrossEncoder(settings.reranker_model, device="cpu")
print("Models cached.")
