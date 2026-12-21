# SMEDocAssist — production image (local Docker + Hugging Face Spaces)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface

# HF Spaces runs containers as uid 1000 — never run the app as root
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch first: avoids ~2 GB of CUDA libraries we don't need
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

USER user

# Bake the embedding + reranker models into the image → no download on cold start.
# download_models.py reads the model names from src/config.py (stdlib + python-dotenv only), so
# copy just that file here: the rest of src/ comes later and code edits keep this layer cached.
COPY --chown=user scripts/download_models.py scripts/
COPY --chown=user src/config.py src/
RUN python scripts/download_models.py

COPY --chown=user src/ src/
COPY --chown=user data/demo/ data/demo/
COPY --chown=user .streamlit/ .streamlit/

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')" || exit 1

CMD ["streamlit", "run", "src/app.py", "--server.port=7860", "--server.address=0.0.0.0"]
