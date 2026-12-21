"""
run_eval.py — Measure retrieval and answer quality on the golden set.

    # 1) Retrieval only (no API key needed) — compares the four retrieval strategies
    python eval/run_eval.py --retrieval-only

    # 2) Full RAG eval with Groq (answers, citations, refusals, optional LLM judge)
    python eval/run_eval.py --judge

Metrics
- Hit@1 / Hit@5 : the gold page is the first / among the top-5 retrieved chunks
- MRR           : mean reciprocal rank of the gold page (1.0 = always first)
- Answer acc.   : answer contains every expected fact (number, name, ...); items with must_qualify
                  also fail if they mention a scoped figure without its scope (e.g. 52 without
                  "Medizintechnik"), reported as "scope" in the failed-items list
- Citation acc. : at least one cited [n] points at the gold page
- Refusal acc.  : unanswerable questions get the "not in the documents" reply
- False refusals: answerable questions that were wrongly refused
- Language match: the answer (or refusal) is in the golden item's expected_language. Checked with an
                  eval-only detector (not the app's), so the app is not graded by its own logic;
                  language-neutral answers such as "6,8 Mio. € [1]" count as a match
- Retries       : HTTP retries the Groq SDK made (rate limits / transient errors); they inflate latency
- TTFT          : time to first token, from question to first streamed answer token (what the user feels)
- Faithfulness  : (--judge) an LLM judge confirms every claim is supported by the cited sources.
                  The judge (JUDGE_MODEL, default qwen/qwen3.8-27b) is a different model family
                  than the generator, so the system is not grading its own answers.

Results are written to eval/results.md so they can be pasted into the README.
"""

import argparse
import json
import logging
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


# Typography the LLM may use that the golden patterns do not: narrow/no-break/thin spaces and
# non-breaking hyphens. The metric should test the fact, not the typography.
_TYPOGRAPHY = str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2009": " ", "\u2007": " ",
                             "\u2011": "-", "\u2010": "-"})


def normalize_text(text: str) -> str:
    return text.translate(_TYPOGRAPHY)


def contains_all(answer: str, patterns: list[str]) -> bool:
    answer = normalize_text(answer)
    return all(re.search(p, answer, flags=re.IGNORECASE) for p in patterns)


def qualified(answer: str, rules: list[dict]) -> bool:
    """Scope check: if the answer mentions a figure matching rule["if"] it must also name its scope
    (rule["require"]). Catches a segment figure presented as the overall one (golden item q21)."""
    answer = normalize_text(answer)
    return all(not re.search(r["if"], answer, flags=re.IGNORECASE)
               or re.search(r["require"], answer, flags=re.IGNORECASE) for r in rules)


# Eval-only answer-language check: independent of rag.detect_language / question_language,
# which now decide the answer language inside the app. Words that are common in one language
# and essentially absent in the other; names and document terms are ignored.
_DE_MARKERS = {"der", "die", "das", "und", "ist", "sind", "war", "wurde", "wurden", "werden", "nicht",
               "mit", "für", "von", "bei", "pro", "im", "auf", "eine", "einen", "können", "haben", "diese"}
_EN_MARKERS = {"the", "is", "are", "was", "were", "not", "with", "for", "of", "by", "per", "at",
               "on", "can", "have", "has", "this", "which", "available"}


def answer_language(text: str) -> str | None:
    words = re.findall(r"\w+", normalize_text(text).lower())
    de = sum(w in _DE_MARKERS for w in words)
    en = sum(w in _EN_MARKERS for w in words)
    return "de" if de > en else "en" if en > de else None


class RetryCounter(logging.Handler):
    """Counts the Groq SDK's own 'Retrying request to ...' log lines (429s, timeouts, 5xx)."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("Retrying request"):
            self.count += 1


def p95(values: list[float]) -> float:
    return sorted(values)[int(0.95 * (len(values) - 1))]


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
    from rag import cited_numbers, format_context, get_llm, is_refusal, prepare, stream_answer

    retries = RetryCounter()
    sdk_log = logging.getLogger("groq._base_client")
    sdk_log.setLevel(logging.INFO)
    sdk_log.addHandler(retries)

    llm = get_llm(streaming=True)  # same streaming path as the app, so TTFT is meaningful
    # No fallback for the judge: silently switching to the generator family would bias the score.
    judge_llm = get_llm(settings.judge_model, fallback=False) if judge else None
    kb = build_kb(False, True)
    per_item, latencies, ttfts = [], [], []
    for item in GOLDEN:
        retries_before = retries.count
        t0 = time.perf_counter()
        prepared = prepare(item["question"], kb, [], llm)
        parts, ttft = [], None
        for token in stream_answer(prepared, llm):
            if token and ttft is None:
                ttft = time.perf_counter() - t0
            parts.append(token)
        latencies.append(time.perf_counter() - t0)
        ttfts.append(ttft if ttft is not None else latencies[-1])
        text = "".join(parts)
        out = {"chunks": prepared.chunks, "cited": sorted(cited_numbers(text))}
        gen_retries = retries.count - retries_before
        refused = is_refusal(text)
        lang = answer_language(text)
        expected = item["expected_language"]
        rec = {"id": item["id"], "question": item["question"], "answer": text, "refused": refused,
               "lang_expected": expected, "lang_detected": lang, "lang_ok": lang in (None, expected),
               "ttft_s": round(ttfts[-1], 3), "latency_s": round(latencies[-1], 3),
               "generator_retries": gen_retries}
        if item.get("unanswerable"):
            rec["correct_refusal"] = refused
        else:
            rec["answer_ok"] = (not refused) and contains_all(text, item["must_contain"])
            if item.get("must_qualify"):
                # Reported separately so a failure says "scope", and also folded into answer accuracy
                rec["scope_ok"] = (not refused) and qualified(text, item["must_qualify"])
                rec["answer_ok"] = rec["answer_ok"] and rec["scope_ok"]
            gold = {c.n for c in out["chunks"] if c.source == item["source"] and c.page == item["page"]}
            rec["citation_ok"] = bool(gold & set(out["cited"]))
            if judge and not refused:
                cited = [c for c in out["chunks"] if c.n in out["cited"]] or out["chunks"]
                verdict = judge_llm.invoke(JUDGE_PROMPT.format(context=format_context(cited), answer=text))
                rec["faithful"] = verdict.content.strip().upper().startswith("YES")
        rec["judge_retries"] = retries.count - retries_before - gen_retries
        per_item.append(rec)
        print(f"{item['id']}: {text[:90]!r}")
        time.sleep(sleep_s)  # stay under Groq free-tier rate limits
    kb.close()
    sdk_log.removeHandler(retries)

    ans = [r for r in per_item if "answer_ok" in r]
    una = [r for r in per_item if "correct_refusal" in r]
    summary = {
        "answer_accuracy": sum(r["answer_ok"] for r in ans) / len(ans),
        "citation_accuracy": sum(r["citation_ok"] for r in ans) / len(ans),
        "refusal_accuracy": sum(r["correct_refusal"] for r in una) / len(una),
        "false_refusal_rate": sum(r["refused"] for r in ans) / len(ans),
        "language_accuracy": sum(r["lang_ok"] for r in per_item) / len(per_item),
        "generator_retries": sum(r["generator_retries"] for r in per_item),
        "questions_with_retries": sum(r["generator_retries"] > 0 for r in per_item),
        "judge_retries": sum(r["judge_retries"] for r in per_item),
        "sleep_s": sleep_s,
        "p50_ttft_s": statistics.median(ttfts),
        "p95_ttft_s": p95(ttfts),
        "p50_latency_s": statistics.median(latencies),
        "p95_latency_s": p95(latencies),
    }
    faithful = [r["faithful"] for r in ans if "faithful" in r]
    if faithful:
        summary["faithfulness"] = sum(faithful) / len(faithful)
    summary["generator_model"] = settings.llm_model
    summary["reasoning_effort"] = settings.llm_reasoning_effort
    if judge:
        summary["judge_model"] = settings.judge_model
    return {"summary": summary, "items": per_item}


def failed_items(items: list[dict]) -> list[tuple[str, list[str]]]:
    checks = ("answer_ok", "scope_ok", "citation_ok", "correct_refusal", "faithful", "lang_ok")
    out = []
    for r in items:
        bad = [c.removesuffix("_ok") for c in checks if r.get(c) is False]
        if bad:
            out.append((r["id"], bad))
    return out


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
        lines.append(f"| Answer language matches question | {s['language_accuracy']:.0%} |")
        lines.append(f"| Time to first token p50 / p95 | {s['p50_ttft_s']:.1f} s / {s['p95_ttft_s']:.1f} s |")
        lines.append(f"| Full answer latency p50 / p95 | {s['p50_latency_s']:.1f} s / {s['p95_latency_s']:.1f} s |")
        lines.append(f"| Rate-limit / transient retries (generator) | {s['generator_retries']} "
                     f"in {s['questions_with_retries']} of {len(GOLDEN)} questions |")
        lines += ["", f"Latency measured on the Groq free tier with a {s['sleep_s']:.0f} s pause between questions; "
                      "TTFT includes retrieval and reranking.", "", f"Generator: `{s['generator_model']}` (reasoning effort: {s['reasoning_effort']}, "
                      f"fallback `{settings.llm_fallback_model}`)"]
        if "judge_model" in s:
            lines.append(f"Judge: `{s['judge_model']}` (different model family, no fallback)")
        failures = failed_items(answers["items"])
        if failures:
            lines += ["", "Failed items:", ""]
            notes = {g["id"]: g.get("note") for g in GOLDEN}
            for rid, checks in failures:
                note = f" — {notes[rid]}" if notes.get(rid) else ""
                lines.append(f"- `{rid}` ({', '.join(checks)}){note}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", action="store_true", help="add LLM-judged faithfulness")
    ap.add_argument("--fake", action="store_true", help="offline smoke test with fake models (CI)")
    # 15 s keeps generator + judge under the free tier's 8K tokens/minute, so latency is not rate-limit waiting
    ap.add_argument("--sleep", type=float, default=15.0)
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
