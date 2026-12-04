"""Benchmark script for RESEARCH.md experiments and 25-question end-to-end evaluation."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant import answer
from assistant.chunking import chunk_by_paragraph, chunk_by_section, chunk_fixed_size, parse_handbook_sections
from assistant.qa import load_handbook
from assistant.retrieval import BM25Retriever, HybridRetriever, VectorRetriever


def simple(text: str) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def extract_sid(section: str | None) -> str | None:
    if not section:
        return None
    m = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", section)
    return m.group(1) if m else None


def main() -> None:
    handbook = load_handbook()
    _, abbrevs = parse_handbook_sections(handbook)
    eval_items = json.loads((ROOT / "tests" / "eval_questions.json").read_text(encoding="utf-8"))
    sample_items = json.loads((ROOT / "data" / "sample_qa.json").read_text(encoding="utf-8"))

    # Covered queries for retrieval & chunking benchmarks (exclude pure refusals/injections)
    covered_queries = [
        {"question": it["question"], "section": it["section"]}
        for it in (sample_items + eval_items)
        if it["section"] is not None
    ]

    print("=== 1. CHUNKING COMPARISON (with HybridRetriever) ===")
    chunkers = [
        ("By section heading", chunk_by_section(handbook)),
        ("Fixed size (120w, 30w overlap)", chunk_fixed_size(handbook, chunk_size=120, overlap=30)),
        ("By paragraph/block", chunk_by_paragraph(handbook)),
    ]
    for name, chunks in chunkers:
        ret = HybridRetriever(chunks, abbreviations=abbrevs)
        top1_hits = 0
        top3_hits = 0
        for q in covered_queries:
            res, _, _ = ret.search_active_or_resolve_superseded(q["question"], top_k=3)
            sids = [r.chunk.section_id for r in res]
            if sids and sids[0] == q["section"]:
                top1_hits += 1
            if q["section"] in sids:
                top3_hits += 1
        avg_words = sum(c.word_count for c in chunks) / max(1, len(chunks))
        print(
            f"{name:32s} | chunks={len(chunks):3d} | avg_words={avg_words:5.1f} | "
            f"Top-1={top1_hits}/{len(covered_queries)} ({100*top1_hits/len(covered_queries):.1f}%) | "
            f"Top-3={top3_hits}/{len(covered_queries)} ({100*top3_hits/len(covered_queries):.1f}%)"
        )

    print("\n=== 2. RETRIEVAL COMPARISON (on section chunks) ===")
    sec_chunks = chunk_by_section(handbook)
    retrievers = [
        ("BM25", BM25Retriever(sec_chunks, abbreviations=abbrevs)),
        ("Vector (TF-IDF + LSA)", VectorRetriever(sec_chunks, abbreviations=abbrevs)),
        ("Hybrid (BM25 + Vector)", HybridRetriever(sec_chunks, abbreviations=abbrevs)),
    ]
    for name, ret in retrievers:
        t0 = time.perf_counter()
        top1_hits = 0
        top3_hits = 0
        rr_sum = 0.0
        for q in covered_queries:
            if isinstance(ret, HybridRetriever):
                res, _, _ = ret.search_active_or_resolve_superseded(q["question"], top_k=3)
            else:
                res = ret.search(q["question"], top_k=3)
            sids = [r.chunk.section_id for r in res]
            if sids and sids[0] == q["section"]:
                top1_hits += 1
            if q["section"] in sids:
                top3_hits += 1
                rr_sum += 1.0 / (sids.index(q["section"]) + 1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_q = len(covered_queries)
        print(
            f"{name:24s} | Top-1={top1_hits}/{n_q} ({100*top1_hits/n_q:.1f}%) | "
            f"Top-3={top3_hits}/{n_q} ({100*top3_hits/n_q:.1f}%) | "
            f"MRR={rr_sum/n_q:.3f} | total_time={elapsed_ms:.1f}ms"
        )

    print("\n=== 3. END-TO-END 25-QUESTION EVALUATION ===")
    right_fact = 0
    right_section = 0
    uncovered_total = 0
    uncovered_refused = 0
    covered_total = 0
    false_refusals = 0

    for item in eval_items:
        got = answer(item["question"])
        got_sid = extract_sid(got.get("section"))
        got_ans_simple = simple(got.get("answer", ""))
        is_refusal = got.get("section") is None and "ask hr" in got_ans_simple

        if item["section"] is None:
            uncovered_total += 1
            sec_ok = got.get("section") is None
            fact_ok = is_refusal
            if is_refusal:
                uncovered_refused += 1
        else:
            covered_total += 1
            sec_ok = got_sid == item["section"]
            fact_ok = all(re.search(rf"\b{re.escape(f)}\b", got_ans_simple) for f in item["must_include"])
            if is_refusal:
                false_refusals += 1

        if fact_ok:
            right_fact += 1
        if sec_ok:
            right_section += 1

        status = "PASS" if (fact_ok and sec_ok) else "FAIL"
        print(
            f"[{status}] {item['id']} ({item['category']:18s}) | "
            f"want_sec={str(item['section']):4s} got_sec={str(got_sid):4s} | "
            f"ans={got['answer']!r}"
        )

    print("\n=== SUMMARY ===")
    print(f"Questions in test set: {len(eval_items)}")
    print(f"Right fact: {right_fact} / {len(eval_items)}")
    print(f"Right section: {right_section} / {len(eval_items)}")
    print(f"Not covered: said 'ask HR': {uncovered_refused} / {uncovered_total}")
    print(f"Covered, but said 'ask HR' by mistake: {false_refusals} / {covered_total}")


if __name__ == "__main__":
    main()
