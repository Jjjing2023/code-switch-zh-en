"""Evaluate the RAG pipeline on the test query set."""

import time
from pathlib import Path

import pandas as pd

from src.rag.pipeline import format_references, run_rag


def main() -> None:
    test_path = Path("data/test_queries.csv")
    if not test_path.exists():
        raise FileNotFoundError("data/test_queries.csv not found; add test queries first.")

    df = pd.read_csv(test_path, quotechar='"')
    results = []
    latencies = []

    for row in df.itertuples(index=False):
        query = row.query
        target_lang = None if getattr(row, "target_language", "auto") in ("auto", "", None) else row.target_language

        start = time.time()
        answer, retrieved = run_rag(query, target_language=target_lang)
        elapsed = time.time() - start

        references = format_references(retrieved)
        results.append(
            {
                "id": row.id,
                "query": query,
                "target_language": getattr(row, "target_language", "auto"),
                "answer": answer,
                "references": references,
                "latency_sec": elapsed,
            }
        )
        latencies.append(elapsed)
        print(f"[{row.id}] {query} ({elapsed:.2f}s)")
        print(answer)
        print("---")

    out_path = Path("data/eval_outputs.csv")
    pd.DataFrame(results).to_csv(out_path, index=False)
    if latencies:
        import numpy as np

        print(
            f"Latency: mean {np.mean(latencies):.2f}s | p50 {np.percentile(latencies,50):.2f}s | p95 {np.percentile(latencies,95):.2f}s"
        )
    print(f"Saved evaluation outputs to {out_path}")


if __name__ == "__main__":
    main()
