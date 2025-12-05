"""Command-line demo for the code-switch RAG system."""

import argparse

from src.rag.pipeline import format_references, run_rag


def main() -> None:
    parser = argparse.ArgumentParser(description="Code-switch aware RAG CLI demo")
    parser.add_argument("query", type=str, help="English/Chinese or mixed query")
    parser.add_argument(
        "--lang", choices=["auto", "English", "Chinese"], default="auto", help="Force answer language"
    )
    args = parser.parse_args()

    target = None if args.lang == "auto" else args.lang
    answer, retrieved = run_rag(args.query, target_language=target)
    print("\n=== RAG Response ===")
    print(answer)
    print("\n=== References ===")
    print(format_references(retrieved))


if __name__ == "__main__":
    main()
