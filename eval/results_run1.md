<!-- Run 1, 2026-12-16: the baseline before the eval-driven fixes (citation brackets, typography,
     code-decided answer language). Kept as the "before" source for the README. Notes:
     - Latency was inflated by Groq free-tier rate-limit retries (2 s pause, 8K tokens/min); not
       comparable with later runs, which use a 15 s pause.
     - This run had no language metric. The README's 58% comes from rescoring its saved answers
       (eval/answers_run1.json) with the language check added later: 14 of 24 matched. -->

### Retrieval (20 questions, DE + EN, 2 documents)

| Strategy | Hit@1 | Hit@5 | MRR | p50 latency |
|---|---|---|---|---|
| Vector only | 75% | 95% | 0.85 | 30 ms |
| BM25 only | 70% | 80% | 0.74 | 0 ms |
| Hybrid (RRF) | 95% | 100% | 0.97 | 29 ms |
| Hybrid + rerank | 100% | 100% | 1.00 | 722 ms |

### End-to-end answers (24 questions incl. 4 unanswerable) — `openai/gpt-oss-120b`

| Metric | Score |
|---|---|
| Answer accuracy | 90% |
| Citation accuracy | 85% |
| Correct refusals (unanswerable) | 100% |
| False refusals | 5% |
| Faithfulness (LLM judge) | 100% |
| Latency p50 / p95 | 6.9 s / 7.3 s |

Generator: `openai/gpt-oss-120b` (reasoning effort: low, fallback `openai/gpt-oss-20b`)
Judge: `qwen/qwen3.8-27b` (different model family, no fallback)
