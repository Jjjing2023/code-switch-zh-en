"""Evaluate the RAG pipeline on the test query set."""

import re
import time
from pathlib import Path
from typing import List, Set

import numpy as np
import pandas as pd

from src.rag.pipeline import format_references, run_rag


def parse_expected_ids(raw: str) -> Set[str]:
    if pd.isna(raw) or not str(raw).strip():
        return set()
    parts = re.split(r"[;,]", str(raw))
    return {p.strip() for p in parts if p.strip()}


def recall_at_k(expected: Set[str], retrieved_ids: List[str], k: int) -> float:
    if not expected:
        return float("nan")
    retrieved_topk = set(map(str, retrieved_ids[:k]))
    hits = len(expected & retrieved_topk)
    return hits / len(expected)


def extract_citations(answer: str) -> List[int]:
    return [int(m) for m in re.findall(r"\[(\d+)\]", answer)]


def main() -> None:
    test_path = Path("data/test_queries.csv")
    if not test_path.exists():
        raise FileNotFoundError("data/test_queries.csv not found; add test queries first.")

    df = pd.read_csv(test_path, quotechar='"')
    results = []
    latencies = []
    rec1_list, rec3_list, rec5_list = [], [], []
    hit3_list = []
    citation_ok_list = []

    for row in df.itertuples(index=False):
        query = row.query
        target_lang = None if getattr(row, "target_language", "auto") in ("auto", "", None) else row.target_language
        expected_ids = parse_expected_ids(getattr(row, "expected_doc_ids", ""))

        start = time.time()
        answer, retrieved = run_rag(query, target_language=target_lang)
        elapsed = time.time() - start

        references = format_references(retrieved)
        ret_ids = [str(i) for i in retrieved.get("ids", [[]])[0]]

        r1 = recall_at_k(expected_ids, ret_ids, 1)
        r3 = recall_at_k(expected_ids, ret_ids, 3)
        r5 = recall_at_k(expected_ids, ret_ids, 5)

        # Citation correctness: all cited numbers refer to existing retrieved items
        citations = extract_citations(answer)
        if citations:
            citation_ok = all(1 <= c <= len(ret_ids) for c in citations)
        else:
            citation_ok = False

        results.append(
            {
                "id": row.id,
                "query": query,
                "target_language": getattr(row, "target_language", "auto"),
                "expected_doc_ids": ";".join(sorted(expected_ids)) if expected_ids else "",
                "answer": answer,
                "references": references,
                "retrieved_ids": ";".join(ret_ids),
                "recall_at1": r1,
                "recall_at3": r3,
                "recall_at5": r5,
                "citation_ok": citation_ok,
                "citation_count": len(citations),
                "latency_sec": elapsed,
            }
        )
        if not np.isnan(r1):
            rec1_list.append(r1)
            rec3_list.append(r3)
            rec5_list.append(r5)
            hit3_list.append(r3 > 0)
        citation_ok_list.append(citation_ok)
        latencies.append(elapsed)
        print(f"[{row.id}] {query} ({elapsed:.2f}s) | R@1 {r1} R@3 {r3}")
        print(answer)
        print("---")

    out_path = Path("data/eval_outputs.csv")
    pd.DataFrame(results).to_csv(out_path, index=False)

    if latencies:
        print(
            f"Latency: mean {np.mean(latencies):.2f}s | p50 {np.percentile(latencies,50):.2f}s | p95 {np.percentile(latencies,95):.2f}s"
        )
    if rec1_list:
        print(
            f"Recall@1 mean {np.mean(rec1_list):.2f} | Recall@3 mean {np.mean(rec3_list):.2f} | Recall@5 mean {np.mean(rec5_list):.2f}"
        )
        print(f"Hit@3 (any expected in top-3): {np.mean(hit3_list)*100:.1f}%")
    if citation_ok_list:
        print(f"Citation OK rate: {np.mean(citation_ok_list)*100:.1f}%")

    print(f"Saved evaluation outputs to {out_path}")


if __name__ == "__main__":
    main()
