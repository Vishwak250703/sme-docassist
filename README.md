# 📄 SMEDocAssist

**Ask questions about German business documents — in German or English — and get answers that cite the exact file and page.**

[![CI](https://github.com/Vishwak250703/sme-docassist/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishwak250703/sme-docassist/actions/workflows/ci.yml)
**Live demo:** _<!-- TODO: add the Streamlit Community Cloud URL after the first deploy -->_

<!-- TODO: replace with a 30-second GIF of: load demo → ask German question → open sources -->

---

## The problem

German SMEs run on PDFs: annual reports, employee handbooks, contracts, supplier terms. Finding one number or rule means
scrolling through dozens of pages, and staff who don't read German well are locked out entirely.

SMEDocAssist lets anyone upload those PDFs and ask in plain German or English:

> **Q:** _How many days per week can office staff work from home?_
> **A:** Office staff can work from home up to two days per week [1]; in production, home office is not possible [1].
> **[1]** Havelwerk_Mitarbeiterhandbuch_2026.pdf — PDF page 3

If the answer isn't in the documents, it says so instead of guessing.

## Features

- **Cited answers.** Every claim carries a `[n]` marker that links to its source entry. The cited passages (file, page, snippet) are shown open below the answer. Pages are labelled "PDF page N", or with the printed page label if the PDF defines one.
- **German ⇄ English.** A multilingual embedding model puts both languages in the same vector space, so you can ask in English about a German PDF.
- **Hybrid retrieval.** Semantic vector search (ChromaDB) plus BM25 keyword search, fused with Reciprocal Rank Fusion. This catches codes like `HW-2025-0815` or `RL-HR-017` that embeddings miss.
- **Cross-encoder reranking.** A multilingual reranker rescores the top passages. It is warmed up at startup, so the first question isn't slow, and it can be switched on and off in the UI.
- **Section-aware chunks.** Every chunk starts with its section path, e.g. `KfW-Mittelstandspanel 2025 › Eigenkapitalquote mit leichtem Plus`, so a figure keeps its section, segment or year. Paths come from the PDF's outline (bookmarks) when it has one, otherwise from font-based heading detection that rejects numbers, figure captions and sentences. If detection isn't confident, chunks get just the document title: a wrong path is worse than none.
- **Header/footer stripping.** Running headers and footers that repeat across pages ("KfW Research", "Seite 3", including alternating even/odd headers) are removed before chunking.
- **Scope-aware answers.** If a figure applies only to a segment, group or year, the answer says so, and an overall figure is preferred over a segment figure.
- **Follow-up questions.** "und 2024?" is rewritten into a standalone question using the chat history before searching.
- **Refuses instead of hallucinating.** It gives a fixed "not in the documents" reply and ignores instructions hidden inside documents.
- **Private per session.** Every browser session gets its own in-memory collection, deleted on reset.
- **Built for a public demo.** File size and page limits, scanned-PDF detection, an LLM fallback model, retries and timeouts.
- **Quota guard.** Each session gets `MAX_QUESTIONS_PER_SESSION` (default 5) LLM-answered questions on the shared key, and resetting doesn't refill them. Visitors can add their own Groq key in the sidebar: it's kept only in the browser session, never stored or logged, and lifts the cap. Groq rate-limit and daily-limit errors show a friendly "demo limit reached" message instead of an error. The suggested-question buttons are answered from pre-written cached answers on the demo documents, with no LLM call.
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
    P --> L[gpt-oss-120b · Groq<br/>fallback: gpt-oss-20b]
    L --> A["Streamed answer<br/>with [n] citations"]

    subgraph Ingestion
      PDF[PDF upload] --> E[PyMuPDF per-page text<br/>headers/footers stripped] --> H[Section path<br/>outline or headings] --> K[Chunks 900 chars<br/>section header + page + hash IDs] --> V
      K --> B
    end
```

| Layer | Choice | Why |
|---|---|---|
| LLM | `openai/gpt-oss-120b` on Groq, fallback `gpt-oss-20b` | Open-weight, multilingual, 131k context, very low latency, free tier; fallback survives rate limits |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | 50+ languages, 384-dim, fast on CPU |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Multilingual, small enough for a CPU Space |
| Vector DB | ChromaDB (in-memory, one collection per session) | Zero ops, and isolation between users |
| Keyword search | `rank-bm25` | Exact-term recall for codes, names and numbers |
| Orchestration | LangChain Core (LCEL) | Streaming, fallbacks and retries out of the box |
| UI | Streamlit | Chat UI with streaming in one Python file |
| Ops | GitHub Actions, Streamlit Community Cloud, Docker (self-host) | Tests on every PR; Community Cloud redeploys on every push to `main` |

## Evaluation

The repo includes a **golden set of 25 questions** (`eval/golden_set.json`) on the bundled demo documents. There are 21 answerable questions in German and English, each with a known page, and 4 unanswerable questions, including one prompt-injection attempt. `q21` is a **segment-vs-overall trap**: the page gives a segment's export share (52 %) before the overall one (38 %). The answer must give 38 %, and fails if it mentions 52 without naming the segment ("Medizintechnik").

```powershell
python eval/run_eval.py --retrieval-only   # compares 4 retrieval strategies, no API key needed
python eval/run_eval.py --judge            # full answers + LLM-judged faithfulness
```

### Retrieval (latest run: 21 answerable questions, DE + EN, 2 documents)

| Strategy | Hit@1 | Hit@5 | MRR | p50 latency |
|---|---|---|---|---|
| Vector only | 67% | 95% | 0.80 | 34 ms |
| BM25 only | 67% | 71% | 0.68 | 1 ms |
| Hybrid (RRF) | 90% | 100% | 0.93 | 43 ms |
| Hybrid + rerank | **95%** | **100%** | **0.97** | 778 ms |

On the 20 questions of run 1, Hybrid + rerank is still **100% / 100% / 1.00**. Its only miss is the new `q21`: the English "export share" matches the German "Exportanteil" weakly, but the gold page is ranked 3rd, so it still reaches the model. Section headers first cost one Hit@1 (`q01`), because the document title in every header pulled "… 2025?" questions to the wrong page. BM25 and the reranker therefore score chunks without the title level; the model and the embeddings keep it.

### End-to-end answers: run 1 vs latest

| Metric | Run 1 (24 questions) | Latest (25 questions incl. `q21`) |
|---|---|---|
| Answer accuracy | 90% | **95%** |
| Citation accuracy | 85% | **95%** |
| Correct refusals (unanswerable) | 100% | 100% |
| False refusals | 5% | 5% |
| Faithfulness (LLM judge) | 100% | 100% |
| Answer language matches question | 58%¹ | **100%** |
| Segment-vs-overall trap (`q21`) | not in set | passed |
| Time to first token p50 / p95 | not measured | 0.7 s / 0.9 s |
| Full answer latency p50 / p95 | 6.9 s / 7.3 s² | 0.7 s / 1.0 s |

Generator: `openai/gpt-oss-120b` (reasoning effort low, fallback `openai/gpt-oss-20b`). Judge: `qwen/qwen3.8-27b`, a different model family with no fallback, so the system isn't grading its own answers. Latency was measured on the Groq free tier with a 15 s pause between questions, and TTFT includes retrieval and reranking. Sources: [`eval/results_run1.md`](eval/results_run1.md) (run 1) and [`eval/results.md`](eval/results.md) (latest).

¹ The first run had no language metric. This number comes from rescoring its saved answers with the language check added later.
² Inflated by free-tier rate-limit retries (2 s pause, 8K tokens/min), so not comparable. The speed-up comes from pacing the eval, not from a faster model.

**Bugs the eval caught:** gpt-oss cited as `【n】`, which broke the UI's source links. 10 of 11 English questions were answered in German. The acronym "IT" flipped the language detector. The metric itself failed correct answers that used a narrow no-break space or wrote "10.7" instead of "10,7". The document title in every section header cost the reranker a Hit@1.

**Bug found by manual testing:** on the real KfW-Mittelstandspanel 2025 report, a segment's equity ratio (33.0 %) was given as the overall figure (30.7 %). That led to the scope rule in the prompt, section headers in every chunk, and the `q21` trap. The KfW PDF itself is not in the repo.

**Known borderline case: `q16`** ("Was regelt die Richtlinie RL-HR-017?"). The handbook only mentions RL-HR-017 as the basis for deviating leave carry-over agreements and never states its scope. A refusal is defensible, so the golden set keeps it as a documented failure instead of loosening the prompt.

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
| Section path in every chunk (contextual chunk headers) | Bare chunk text | A chunk that says "fiel auf 33,0 %" doesn't say which segment it describes; the section heading does. |
| PDF outline first, font heuristic second, title only when unsure | Font heuristic only | Reports often set chapters in body-size bold under larger summary headings, so font size gets the hierarchy wrong. A wrong section path misleads more than no path. |
| Document title left out of BM25 and reranker text | Same text everywhere | The title is in every chunk of a file, so for keyword and cross-encoder scoring it is pure noise (eval: `q01` lost rank 1). |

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

Instead of `.env` you can put the key in `.streamlit/secrets.toml` (`GROQ_API_KEY = "gsk_…"`); it is git- and docker-ignored. Settings are read from the environment first, then from `st.secrets`.

## Deploy

**Streamlit Community Cloud (the public demo, free).** The app runs from `requirements.txt` directly, with no Docker. It installs CPU-only PyTorch itself.

1. At [share.streamlit.io](https://share.streamlit.io), click **Create app** and deploy from GitHub: repository `Vishwak250703/sme-docassist`, branch `main`, main file path `src/app.py`.
2. Under **Advanced settings**, choose **Python 3.11** (3.12 also works) and add the secrets:
   ```toml
   GROQ_API_KEY = "gsk_…"
   # optional: MAX_QUESTIONS_PER_SESSION = "5"
   ```
3. Deploy. The first start downloads the embedding model and the reranker (about 1 GB), so it takes a few minutes. After that, every push to `main` redeploys the app.

**Memory.** Community Cloud gives an app about 2.7 GB of RAM. Measured locally (float32, 2 threads), the app's model stack peaks at about **2.2 GB**: about 1.1 GB for the embedding model, 0.8 GB for the reranker, and the rest for Python, Streamlit and the indexes, with the demo documents, a 31-page report and four sessions loaded. Each extra session with such a report adds roughly 10 MB. If the app runs out of memory, set `RERANKER_ENABLED = "false"`. That saves about 0.8 GB, at the cost of Hit@1 dropping from 95% to 90% (eval). bfloat16 would halve the weights but made reranking 19× slower on CPU.

**Self-host with Docker.** `docker compose up --build` serves the same app on http://localhost:8501, with both models baked into the image. Pass `GROQ_API_KEY` as an environment variable.

## Tests

```powershell
pytest -q        # 75 tests, fully offline (fake embeddings + fake LLM), ~1 min
ruff check .
```

The tests cover page-aware ingestion, section paths (synthetic KfW-style PDF with a running header, a big-number callout and a figure caption; PDF outlines; the title-only fallback), page labels, oversized, corrupt and scanned PDFs, RRF math, BM25 exact-code matching, reranking, **session isolation**, deduplication, citation parsing and linking, answer-language control, the eval's scope check, follow-up condensing, graceful LLM failure, the demo quota guard (cap, own key never logged, friendly Groq limit messages, cached demo answers checked against the PDFs), and a full Streamlit UI flow (sources open by default, panel state across reruns, reranker warm-up).

## Project structure

```
sme-docassist/
├── src/
│   ├── app.py          # Streamlit UI (demo docs, uploads, streaming chat, sources)
│   ├── config.py       # all settings, overridable via env vars
│   ├── ingest.py       # PDF → section-headed, page-tagged, deduplicated chunks + guardrails
│   ├── retrieval.py    # per-session KnowledgeBase: vectors + BM25 + RRF + rerank
│   └── rag.py          # condense → retrieve → cited answer, LLM fallback
├── eval/
│   ├── golden_set.json # 25 questions with gold pages / expected facts
│   └── run_eval.py     # retrieval + answer + faithfulness metrics
├── tests/              # pytest suite incl. Streamlit AppTest
├── data/demo/          # two fictional company PDFs (generated)
├── scripts/            # demo PDF generator, model pre-download
├── Dockerfile          # self-host image: CPU torch, non-root, models baked in, port 7860
└── .github/workflows/  # CI: lint, tests, eval smoke test, docker build
```

## Limitations & roadmap

- [ ] OCR for scanned PDFs (Tesseract). Scans are detected and flagged today.
- [ ] DOCX / XLSX ingestion
- [ ] Persistent multi-tenant storage (Qdrant or pgvector) with authentication
- [ ] Table-aware parsing for complex financial tables
- [ ] Token-level streaming of citations as clickable links into the PDF viewer
- [ ] Footnote handling (footnotes are currently kept as body text)

## Changelog

**v3** (production upgrade): fixed the failing Docker build (pinned dependencies), fixed cross-user data leakage, added page citations, hybrid search, reranking, follow-up questions, guardrails, an eval harness, tests, CI/CD and a demo mode. Merged `app.py` and `app_v2.py` into one app.
**v3.1** (manual test with a real report): section headers in every chunk (PDF outline or heading detection, title-only fallback), running header/footer stripping, scope-aware answers, clickable `[n]` citations with sources shown open, reranker warm-up, printed page labels, the `q21` segment-vs-overall eval trap.
**Demo hosting**: moved from Hugging Face Docker Spaces (now paid) to Streamlit Community Cloud. Added CPU-only torch in `requirements.txt`, settings from `st.secrets`, and an SQLite fallback for ChromaDB on Debian 11. The Dockerfile stays as the self-host option.
**v2**: PDF upload. **v1**: single-document RAG prototype.

---

_Demo company "Havelwerk Präzisionstechnik GmbH" and all its figures are fictional._
