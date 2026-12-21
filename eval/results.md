### Retrieval (21 questions, DE + EN, 2 documents)

| Strategy | Hit@1 | Hit@5 | MRR | p50 latency |
|---|---|---|---|---|
| Vector only | 67% | 95% | 0.80 | 34 ms |
| BM25 only | 67% | 71% | 0.68 | 1 ms |
| Hybrid (RRF) | 90% | 100% | 0.93 | 43 ms |
| Hybrid + rerank | 95% | 100% | 0.97 | 778 ms |

### End-to-end answers (25 questions incl. 4 unanswerable) — `openai/gpt-oss-120b`

| Metric | Score |
|---|---|
| Answer accuracy | 95% |
| Citation accuracy | 95% |
| Correct refusals (unanswerable) | 100% |
| False refusals | 5% |
| Faithfulness (LLM judge) | 100% |
| Answer language matches question | 100% |
| Time to first token p50 / p95 | 0.7 s / 0.9 s |
| Full answer latency p50 / p95 | 0.7 s / 1.0 s |
| Rate-limit / transient retries (generator) | 0 in 0 of 25 questions |

Latency measured on the Groq free tier with a 15 s pause between questions; TTFT includes retrieval and reranking.

Generator: `openai/gpt-oss-120b` (reasoning effort: low, fallback `openai/gpt-oss-20b`)
Judge: `qwen/qwen3.8-27b` (different model family, no fallback)

Failed items:

- `q16` (answer, citation) — borderline: the handbook only references RL-HR-017 as the basis for deviating leave carry-over agreements and never states its scope, so a refusal is defensible
