# ── Base Image ─────────────────────────────────────────────────────────────────
# Python 3.11 slim — smaller image size than full Python
FROM python:3.11-slim

# ── Set working directory inside the container ─────────────────────────────────
# All commands after this run from /app
WORKDIR /app

# ── Install system dependencies ────────────────────────────────────────────────
# These are needed by PyMuPDF (fitz) to process PDFs
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Copy requirements first (Docker layer caching) ────────────────────────────
# If requirements.txt hasn't changed, Docker skips this step on rebuild
# This makes rebuilds much faster
COPY requirements.txt .

# ── Install Python dependencies ────────────────────────────────────────────────
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy project files into container ─────────────────────────────────────────
COPY src/ ./src/
# Copy data folder if it exists (may be empty — PDFs added at runtime)
COPY data/ ./data/
RUN mkdir -p /app/data/raw /app/data/processed

# ── Expose Streamlit port ──────────────────────────────────────────────────────
# Streamlit runs on 8501 by default
EXPOSE 8501

# ── Health check ──────────────────────────────────────────────────────────────
# Docker checks this to know if the container is running properly
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# ── Start command ──────────────────────────────────────────────────────────────
# This runs when the container starts
# --server.address=0.0.0.0 makes it accessible outside the container
CMD ["python", "-m", "streamlit", "run", "src/app_v2.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]