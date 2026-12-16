---
title: SMEDocAssist
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 📄 SMEDocAssist

**Ask questions about German business documents — in German or English — and get answers that cite the exact file and page.**

[![CI](https://github.com/Vishwak250703/sme-docassist/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishwak250703/sme-docassist/actions/workflows/ci.yml)
**Live demo:** _<!-- TODO: add Hugging Face Space URL after first deploy -->_

<!-- TODO: replace with a 30-second GIF of: load demo → ask German question → open sources -->

---

## The problem

German SMEs run on PDFs: annual reports, employee handbooks, contracts, supplier terms. Finding one number or rule means
scrolling through dozens of pages, and staff who don't read German well are locked out entirely.

SMEDocAssist lets anyone upload those PDFs and ask in plain German or English:

> **Q:** _How many days per week can office staff work from home?_
> **A:** Office staff can work from home up to two days per week [1]; in production, home office is not possible [1].
> **[1]** Havelwerk_Mitarbeiterhandbuch_2026.pdf — page 3

If the answer isn't in the documents, it says so instead of guessing.

## Features

- **Cited answers.** Every claim carries a `[n]` marker linked to file and page, and the cited passages are shown below the answer.
- **German ⇄ English.** A multilingual embedding model puts both languages in the same vector space, so you can ask in English about a German PDF.
- **Hybrid retrieval.** Semantic vector search (ChromaDB) plus BM25 keyword search, fused with Reciprocal Rank Fusion. This catches codes like `HW-2025-0815` or `RL-HR-017` that embeddings miss.
- **Cross-encoder reranking.** A multilingual reranker rescores the top passages. It can be switched on and off in the UI.
- **Follow-up questions.** "und 2024?" is rewritten into a standalone question using the chat history before searching.
- **Refuses instead of hallucinating.** It gives a fixed "not in the documents" reply and ignores instructions hidden inside documents.
- **Private per session.** Every browser session gets its own in-memory collection, deleted on reset.
- **Built for a public demo.** File size, page and question limits, scanned-PDF detection, an LLM fallback model, retries and timeouts.
- **One-click demo.** Two fictional company documents are bundled, so you can try it without uploading anything.

## Architecture

```mermaid
flowchart LR
    U[User question<br/>DE / EN] --> C{Chat history?}
    C -- yes --> R[Condense to<br/>standalone question]
    C -- no --> S
    R --> S
    subgraph Retrieval
      S[Query] --> V[Vector search<br/>ChromaDB · multilingual MiniLM]
      S --> B[BM25 keyword search]
      V --> F[Reciprocal Rank Fusion]
      B --> F
      F --> X[Cross-encoder rerank<br/>mMiniLM mMARCO]
    end
    X --> P[Prompt with numbered<br/>sources + file/page]
    P --> L[Llama 3.3 70B · Groq<br/>fallback: Llama 3.1 8B]
    L --> A["Streamed answer<br/>with [n] citations"]

    subgraph Ingestion
      PDF[PDF upload] --> E[PyMuPDF per-page text] --> K[Chunks 900 chars<br/>page + hash IDs] --> V
      K --> B
    end
```

| Layer | Choice | Why |
|---|---|---|
| LLM | Llama 3.3 70B on Groq, fallback Llama 3.1 8B | Strong German, very low latency, free tier; fallback survives rate limits |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | 50+ languages, 384-dim, fast on CPU |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Multilingual, small enough for a CPU Space |
| Vector DB | ChromaDB (in-memory, one collection per session) | Zero ops, and isolation between users |
| Keyword search | `rank-bm25` | Exact-term recall for codes, names and numbers |
| Orchestration | LangChain Core (LCEL) | Streaming, fallbacks and retries out of the box |
| UI | Streamlit | Chat UI with streaming in one Python file |
| Ops | Docker, GitHub Actions, Hugging Face Spaces | Tests on every push, auto-deploy on `main` |

## Evaluation

The repo includes a **golden set of 24 questions** (`eval/golden_set.json`) on the bundled demo documents. There are 20 answerable questions in German and English, each with a known page, and 4 unanswerable questions, including one prompt-injection attempt.

```powershell
python eval/run_eval.py --retrieval-only   # compares 4 retrieval strategies, no API key needed
python eval/run_eval.py --judge            # full answers + LLM-judged faithfulness
```

<!-- TODO: paste the contents of eval/results.md here after running the eval -->

## Design decisions & trade-offs

| Decision | Alternative | Reasoning |
|---|---|---|
| Hybrid BM25 + vectors with RRF | Vectors only | Business docs are full of identifiers and figures. RRF needs no score calibration between the two retrievers. |
| Reranking a pool of 12, keeping 5 | Send 12 chunks to the LLM | Fewer, better chunks mean lower cost and less "lost in the middle". The reranker adds about 0.3–1 s on CPU, so it's a toggle. |
| Per-page extraction, ~900-char chunks | Whole-document text, 500-char chunks | Page metadata makes citations possible. Bigger chunks keep table rows and their headers together. |
| One retrieval call feeds both the prompt and the citations | Retrieve again for display | v2 retrieved twice, so the shown sources could differ from what the model read. |
| In-memory collection per session | One persistent shared DB | Shared storage leaked one user's uploads into another user's answers. A persistent per-tenant DB (Qdrant or pgvector) is the next step for real customers. |
| Deterministic chunk IDs (file hash + page + position) | Random IDs | Re-uploading a file doesn't create duplicate vectors. |
| Condense follow-ups before retrieval | Send the whole history to the retriever | Short follow-ups like "und 2024?" retrieve nothing on their own. Rewriting costs one small LLM call. |
| Strict refusal string | Free-form "I don't know" | Makes refusals machine-checkable in the eval and consistent in the UI. |

## Quick start

```powershell
git clone https://github.com/Vishwak250703/sme-docassist.git
cd sme-docassist
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env        # then add your GROQ_API_KEY (free at console.groq.com)
streamlit run src/app.py
```

Click **Load demo documents** and try *"Wie hoch war der Umsatz 2025?"*.

**Docker**

```powershell
docker compose up --build     # http://localhost:8501
```

**Deploy to Hugging Face Spaces.** Create a Docker Space and add the `GROQ_API_KEY` secret there. Then add `HF_TOKEN` and `HF_SPACE` as GitHub repo secrets. Every green CI run on `main` deploys automatically (`.github/workflows/deploy-hf.yml`).

## Tests

```powershell
pytest -q        # 23 tests, fully offline (fake embeddings + fake LLM), ~3 s
ruff check .
```

The tests cover page-aware ingestion, oversized, corrupt and scanned PDFs, RRF math, BM25 exact-code matching, reranking, **session isolation**, deduplication, citation parsing, follow-up condensing, graceful LLM failure, and a full Streamlit UI flow.

## Project structure

```
sme-docassist/
├── src/
│   ├── app.py          # Streamlit UI (demo docs, uploads, streaming chat, sources)
│   ├── config.py       # all settings, overridable via env vars
│   ├── ingest.py       # PDF → page-tagged, deduplicated chunks + guardrails
│   ├── retrieval.py    # per-session KnowledgeBase: vectors + BM25 + RRF + rerank
│   └── rag.py          # condense → retrieve → cited answer, LLM fallback
├── eval/
│   ├── golden_set.json # 24 questions with gold pages / expected facts
│   └── run_eval.py     # retrieval + answer + faithfulness metrics
├── tests/              # pytest suite incl. Streamlit AppTest
├── data/demo/          # two fictional company PDFs (generated)
├── scripts/            # demo PDF generator, model pre-download
├── Dockerfile          # CPU torch, non-root, models baked in, port 7860
└── .github/workflows/  # CI (lint, tests, eval smoke, docker build) + HF deploy
```

## Limitations & roadmap

- [ ] OCR for scanned PDFs (Tesseract). Scans are detected and flagged today.
- [ ] DOCX / XLSX ingestion
- [ ] Persistent multi-tenant storage (Qdrant or pgvector) with authentication
- [ ] Table-aware parsing for complex financial tables
- [ ] Token-level streaming of citations as clickable links into the PDF viewer

## Changelog

**v3** (production upgrade): fixed the failing Docker build (pinned dependencies), fixed cross-user data leakage, added page citations, hybrid search, reranking, follow-up questions, guardrails, an eval harness, tests, CI/CD and a demo mode. Merged `app.py` and `app_v2.py` into one app.
**v2**: PDF upload. **v1**: single-document RAG prototype.

---

_Demo company "Havelwerk Präzisionstechnik GmbH" and all its figures are fictional._
