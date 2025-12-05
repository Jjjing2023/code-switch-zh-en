"""Command-line demo for the code-switch RAG system."""

import argparse

from src.rag.pipeline import format_references, run_rag


def main() -> None:
    parser = argparse.ArgumentParser(description="Code-switch aware RAG CLI demo")
    parser.add_argument("query", type=str, help="English/Chinese or mixed query")
    args = parser.parse_args()

    answer, retrieved = run_rag(args.query)
    print("\n=== RAG Response ===")
    print(answer)
    print("\n=== References ===")
    print(format_references(retrieved))


if __name__ == "__main__":
    main()
