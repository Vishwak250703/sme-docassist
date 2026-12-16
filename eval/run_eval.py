"""
run_eval.py — Measure retrieval and answer quality on the golden set.

    # 1) Retrieval only (no API key needed) — compares the four retrieval strategies
    python eval/run_eval.py --retrieval-only

    # 2) Full RAG eval with Groq (answers, citations, refusals, optional LLM judge)
    python eval/run_eval.py --judge

Metrics
- Hit@1 / Hit@5 : the gold page is the first / among the top-5 retrieved chunks
- MRR           : mean reciprocal rank of the gold page (1.0 = always first)
- Answer acc.   : answer contains every expected fact (number, name, ...)
- Citation acc. : at least one cited [n] points at the gold page
- Refusal acc.  : unanswerable questions get the "not in the documents" reply
- False refusals: answerable questions that were wrongly refused
- Faithfulness  : (--judge) an LLM judge confirms every claim is supported by the cited sources

Results are written to eval/results.md so they can be pasted into the README.
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import settings  # noqa: E402
from ingest import ingest_pdf_path  # noqa: E402
from retrieval import KnowledgeBase  # noqa: E402

GOLDEN = json.loads((ROOT / "eval" / "golden_set.json").read_text(encoding="utf-8"))
CONFIGS = [("Vector only", "vector", False), ("BM25 only", "bm25", False),
           ("Hybrid (RRF)", "hybrid", False), ("Hybrid + rerank", "hybrid", True)]


def build_kb(fake: bool, use_reranker: bool) -> KnowledgeBase:
    if fake:
        sys.path.insert(0, str(ROOT / "tests"))
        from conftest import HashEmbeddings, OverlapReranker

        kb = KnowledgeBase(embeddings=HashEmbeddings(), reranker=OverlapReranker(), use_reranker=use_reranker)
    else:
        kb = KnowledgeBase(use_reranker=use_reranker)
    for pdf in sorted(settings.demo_dir.glob("*.pdf")):
        kb.add(ingest_pdf_path(pdf))
    return kb


def rank_of_gold(chunks, item) -> int | None:
    for c in chunks:
        if c.source == item["source"] and c.page == item["page"]:
            return c.n
    return None


def contains_all(answer: str, patterns: list[str]) -> bool:
    return all(re.search(p, answer, flags=re.IGNORECASE) for p in patterns)


def eval_retrieval(fake: bool) -> list[dict]:
    answerable = [g for g in GOLDEN if not g.get("unanswerable")]
    rows = []
    for name, mode, rerank in CONFIGS:
        kb = build_kb(fake, rerank)
        ranks, lat = [], []
        for item in answerable:
            t0 = time.perf_counter()
            chunks, _ = kb.search(item["question"], mode=mode, k=5)
            lat.append((time.perf_counter() - t0) * 1000)
            ranks.append(rank_of_gold(chunks, item))
        kb.close()
        n = len(ranks)
        rows.append({
            "config": name,
            "hit@1": sum(r == 1 for r in ranks) / n,
            "hit@5": sum(r is not None for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n,
            "p50_ms": statistics.median(lat),
            "misses": [item["id"] for item, r in zip(answerable, ranks, strict=True) if r is None],
        })
    return rows


JUDGE_PROMPT = (
    "You check a RAG system. SOURCES are numbered passages. ANSWER cites them as [n].\n"
    "Is every factual claim in ANSWER supported by the cited SOURCES? Reply with exactly YES or NO.\n\n"
    "SOURCES:\n{context}\n\nANSWER:\n{answer}"
)


def eval_answers(judge: bool, sleep_s: float) -> dict:
    from rag import answer, format_context, get_llm, is_refusal

    llm = get_llm()
    judge_llm = get_llm(settings.llm_model) if judge else None
    kb = build_kb(False, True)
    per_item, latencies = [], []
    for item in GOLDEN:
        t0 = time.perf_counter()
        out = answer(item["question"], kb, llm)
        latencies.append(time.perf_counter() - t0)
        text, refused = out["answer"], is_refusal(out["answer"])
        rec = {"id": item["id"], "question": item["question"], "answer": text, "refused": refused}
        if item.get("unanswerable"):
            rec["correct_refusal"] = refused
        else:
            rec["answer_ok"] = (not refused) and contains_all(text, item["must_contain"])
            gold = {c.n for c in out["chunks"] if c.source == item["source"] and c.page == item["page"]}
            rec["citation_ok"] = bool(gold & set(out["cited"]))
            if judge and not refused:
                cited = [c for c in out["chunks"] if c.n in out["cited"]] or out["chunks"]
                verdict = judge_llm.invoke(JUDGE_PROMPT.format(context=format_context(cited), answer=text))
                rec["faithful"] = verdict.content.strip().upper().startswith("YES")
        per_item.append(rec)
        print(f"{item['id']}: {text[:90]!r}")
        time.sleep(sleep_s)  # stay under Groq free-tier rate limits
    kb.close()

    ans = [r for r in per_item if "answer_ok" in r]
    una = [r for r in per_item if "correct_refusal" in r]
    summary = {
        "answer_accuracy": sum(r["answer_ok"] for r in ans) / len(ans),
        "citation_accuracy": sum(r["citation_ok"] for r in ans) / len(ans),
        "refusal_accuracy": sum(r["correct_refusal"] for r in una) / len(una),
        "false_refusal_rate": sum(r["refused"] for r in ans) / len(ans),
        "p50_latency_s": statistics.median(latencies),
        "p95_latency_s": sorted(latencies)[int(0.95 * (len(latencies) - 1))],
    }
    faithful = [r["faithful"] for r in ans if "faithful" in r]
    if faithful:
        summary["faithfulness"] = sum(faithful) / len(faithful)
    return {"summary": summary, "items": per_item}


def to_markdown(retrieval_rows, answers=None) -> str:
    n_ans = sum(not g.get("unanswerable") for g in GOLDEN)
    lines = [f"### Retrieval ({n_ans} questions, DE + EN, 2 documents)", "",
             "| Strategy | Hit@1 | Hit@5 | MRR | p50 latency |", "|---|---|---|---|---|"]
    for r in retrieval_rows:
        lines.append(f"| {r['config']} | {r['hit@1']:.0%} | {r['hit@5']:.0%} | {r['mrr']:.2f} | {r['p50_ms']:.0f} ms |")
    if answers:
        s = answers["summary"]
        lines += ["", f"### End-to-end answers ({len(GOLDEN)} questions incl. "
                      f"{len(GOLDEN) - n_ans} unanswerable) — `{settings.llm_model}`", "",
                  "| Metric | Score |", "|---|---|",
                  f"| Answer accuracy | {s['answer_accuracy']:.0%} |",
                  f"| Citation accuracy | {s['citation_accuracy']:.0%} |",
                  f"| Correct refusals (unanswerable) | {s['refusal_accuracy']:.0%} |",
                  f"| False refusals | {s['false_refusal_rate']:.0%} |"]
        if "faithfulness" in s:
            lines.append(f"| Faithfulness (LLM judge) | {s['faithfulness']:.0%} |")
        lines.append(f"| Latency p50 / p95 | {s['p50_latency_s']:.1f} s / {s['p95_latency_s']:.1f} s |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", action="store_true", help="add LLM-judged faithfulness")
    ap.add_argument("--fake", action="store_true", help="offline smoke test with fake models (CI)")
    ap.add_argument("--sleep", type=float, default=2.0)
    args = ap.parse_args()

    retrieval_rows = eval_retrieval(args.fake)
    answers = None if (args.retrieval_only or args.fake) else eval_answers(args.judge, args.sleep)
    md = to_markdown(retrieval_rows, answers)
    print("\n" + md)
    for r in retrieval_rows:
        if r["misses"]:
            print(f"{r['config']} missed: {', '.join(r['misses'])}")
    if not args.fake:
        (ROOT / "eval" / "results.md").write_text(md, encoding="utf-8")
        if answers:
            (ROOT / "eval" / "answers.json").write_text(
                json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
