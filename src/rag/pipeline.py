"""Lightweight RAG pipeline orchestrating detection, retrieval, and response generation."""

from dataclasses import asdict
from typing import List, Tuple

from rich.console import Console

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data.build_knowledge_base import load_knowledge_base
from src.detection.code_switch import detect_segments
from src.retrieval.index_builder import query_index

console = Console()


def summarize_segments(segments: List[Tuple[str, str]]) -> str:
    return " | ".join(f"[{lbl}] {txt}" for txt, lbl in segments)


def generate_answer(query: str, retrieved: dict) -> str:
    """Placeholder generator: simply echoes query and top contexts."""
    contexts = []
    for doc, meta in zip(retrieved.get("documents", [[]])[0], retrieved.get("metadatas", [[]])[0]):
        title = meta.get("title", "")
        contexts.append(f"{title}: {doc}")
    context_text = "\n".join(contexts)
    return f"Q: {query}\nRelevant passages:\n{context_text}\n\n[Placeholder answer generated from context]"


def run_rag(query: str, config: PipelineConfig = DEFAULT_CONFIG) -> str:
    """End-to-end RAG execution for a single query."""
    console.log("Loading knowledge base", asdict(config.paths))
    kb_df = load_knowledge_base(config.paths.knowledge_base_csv)
    segments = detect_segments(query.split())
    console.log(f"Code-switch segments: {summarize_segments(segments)}")

    console.log("Querying index")
    results = query_index(
        query=query,
        persist_dir=config.paths.chroma_db_dir,
        collection_name="kb",
        embedding_model=config.retrieval.embedding_model,
        top_k=config.retrieval.top_k,
    )

    answer = generate_answer(query, results)
    console.log("Generated answer")
    return answer


__all__ = ["run_rag"]
