---
title: SMEDocAssist
emoji: 📄
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 8501
---
# 📄 SMEDocAssist

> A Retrieval-Augmented Generation (RAG) assistant that answers business questions from German PDF documents — in German or English.

Built as a portfolio project to demonstrate production-ready Gen AI engineering skills including document ingestion, vector embeddings, semantic search, and LLM integration.

---

## 🎯 Problem Statement

German small and medium enterprises (SMEs) deal with large volumes of documents — financial reports, government publications, contracts, and manuals — mostly in German. Finding specific information inside these documents is time-consuming.

**SMEDocAssist** lets users upload any German PDF and ask questions about it in natural language — getting precise, cited answers in seconds.

---

## 🏗️ Architecture
```
User Question
      │
      ▼
┌─────────────────┐
│   Streamlit UI  │  ← app.py / app_v2.py
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Query Service  │  ← query_service.py
│  (RAG Chain)    │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌───────┐  ┌──────────────────────┐
│ Groq  │  │  ChromaDB            │
│  LLM  │  │  Vector Store        │  ← embeddings.py
│Llama3 │  │  (384-dim vectors)   │
└───────┘  └──────────┬───────────┘
                      │
                      ▼
           ┌─────────────────────┐
           │   ingest.py         │
           │   PDF → 212 chunks  │
           └─────────────────────┘
                      │
                      ▼
           ┌─────────────────────┐
           │   data/raw/*.pdf    │
           └─────────────────────┘
```

**Flow:**
1. PDF is loaded and split into 500-character overlapping chunks
2. Each chunk is converted to a 384-dimensional vector using a multilingual model
3. All vectors are stored in ChromaDB on disk
4. At query time, the question is vectorized and top-4 similar chunks are retrieved
5. Retrieved chunks + question are sent to Groq LLM with a strict prompt
6. LLM returns a grounded answer with source citations

---

## 🛠️ Tech Stack

| Component | Technology | Why |
|---|---|---|
| Language | Python 3.11 | Industry standard for Gen AI |
| LLM | Llama 3.1 8B via Groq API | Free, fast inference |
| Embeddings | paraphrase-multilingual-MiniLM-L12-v2 | Trained on 50+ languages including German |
| Vector DB | ChromaDB | Local, no API cost, persistent storage |
| RAG Framework | LangChain | Industry standard for RAG pipelines |
| PDF Processing | PyMuPDF (fitz) | Accurate text extraction |
| Frontend | Streamlit | Fast UI prototyping |
| Environment | python-dotenv | Secure API key management |

---

## 📁 Project Structure
```
sme-docassist/
├── src/
│   ├── ingest.py           # PDF loading and text chunking
│   ├── embeddings.py       # Vector creation and ChromaDB storage
│   ├── query_service.py    # RAG chain with Groq LLM
│   ├── app.py              # Streamlit UI v1 (pre-loaded PDF)
│   └── app_v2.py           # Streamlit UI v2 (PDF upload)
├── data/
│   ├── raw/                # Add your PDF files here (not tracked in Git)
│   └── processed/          # Reserved for future use
├── screenshots/            # App demo screenshots
│   ├── 01_welcome_screen.png
│   ├── 02_pdf_uploaded.png
│   ├── 03_german_question.png
│   ├── 04_english_question.png
│   └── 05_source_chunks.png
├── notebooks/              # Experiments and exploration
├── tests/                  # Unit tests
├── chroma_db/              # Auto-generated vector store (gitignored)
├── Dockerfile              # Container recipe
├── docker-compose.yml      # Container run configuration
├── .env                    # API keys (gitignored)
├── .env.example            # Template for required keys
├── requirements.txt        # Python dependencies
└── README.md
```

---

## ⚡ Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/Vishwak250703/sme-docassist.git
cd sme-docassist
```

### 2. Create and activate virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up API keys
```bash
cp .env.example .env
```

Edit `.env` and add your keys:
```
GROQ_API_KEY=your_groq_key_here
HUGGINGFACE_TOKEN=your_hf_token_here
```

Get your free keys:
- Groq API: https://console.groq.com
- HuggingFace: https://huggingface.co/settings/tokens

### 5. Add a PDF document

Place any PDF inside `data/raw/` folder — this folder is not tracked
in Git for privacy reasons. Any German or English business document works.

> **Note:** The app also supports direct PDF upload through the UI (v2).
> No PDF in `data/raw/` is required to run `app_v2.py`.

### 6. Build the vector store
```bash
python src/embeddings.py
```

This runs once — creates the ChromaDB vector store from your PDF.

### 7. Run the app
```bash
# v1 — pre-loaded document
python -m streamlit run src/app.py

# v2 — upload any PDF
python -m streamlit run src/app_v2.py
```

Open your browser at `http://localhost:8501`

---
## 📸 Screenshots

### Welcome Screen — Upload your PDF to get started
![Welcome Screen](screenshots/01_welcome_screen.png)

### PDF Uploaded — Document ready for questions
![PDF Uploaded](screenshots/02_pdf_uploaded.png)

### German Question — Answers in German
![German Question](screenshots/03_german_question.png)

### English Question — Answers in English
![English Question](screenshots/04_english_question.png)

### Source Chunks — Full transparency on retrieved context
![Source Chunks](screenshots/05_source_chunks.png)



## 💬 Sample Prompts to Try

**In German:**
```
Was sind die Steuereinnahmen im Februar 2026?
Wie hoch ist das Finanzierungsdefizit des Bundes?
Wie viele Briefmarken gibt das BMF jährlich heraus?
```

**In English:**
```
What is the federal budget deficit?
What are the tax revenues in February 2026?
Summarize the document in 3 bullet points.
```

---

## 🔍 How RAG Works (Interview-Ready Explanation)

Traditional LLMs answer from training data — they can hallucinate and don't know your private documents.

**RAG solves this by:**
1. **Retrieval** — finding the most relevant chunks from your document using semantic search
2. **Augmentation** — adding those chunks as context to the LLM prompt
3. **Generation** — the LLM answers based only on the retrieved context

This means answers are always grounded in your actual document, with source citations to verify.

---

## ⚙️ Key Design Decisions

**Why multilingual embeddings?**
German compound words like *Bundeshaushalt* or *Steuereinnahmen* are not handled well by English-only models. `paraphrase-multilingual-MiniLM-L12-v2` was trained on 50+ languages — retrieval quality on German text is significantly better.

**Why temperature=0.0?**
This is a business document assistant — consistency and accuracy matter more than creativity. Temperature 0 means the same question always gets the same answer.

**Why chunk_overlap=50?**
Without overlap, a sentence split across two chunks would lose context at the boundary. 50-character overlap ensures no information is lost between chunks.

**Why ChromaDB over Pinecone/Weaviate?**
For a portfolio project and privacy-aware use case, local storage is ideal. No API costs, no data leaving the machine — important for SMEs handling confidential documents.

---

## ⚠️ Limitations

- Only processes PDF files (no Word, Excel, or scanned images yet)
- Page numbers not extracted from metadata (shown as "unknown")
- No authentication — anyone with the URL can access the app
- ChromaDB is local only — not suitable for multi-user cloud deployment as-is
- Large PDFs (100+ pages) may take 1-2 minutes to embed on first run

---

## 🚀 Future Work

- [ ] Add OCR support for scanned PDFs (Tesseract)
- [ ] Support multiple document formats (DOCX, XLSX)
- [ ] Add page number extraction to source citations
- [ ] Deploy to HuggingFace Spaces with Docker
- [ ] Add evaluation metrics (RAGAS framework)
- [ ] Add conversation memory for follow-up questions

---

## 👨‍💻 Author

**Vishwak Narayana**
BTech Graduate | MSc Big Data & AI (SRH Berlin, incoming)
Building a Gen AI portfolio before starting my Masters in Germany.

- GitHub: [@Vishwak250703](https://github.com/Vishwak250703)

---

## 📄 License

MIT License — free to use and modify.