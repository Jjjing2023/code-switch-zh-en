"""Lightweight RAG pipeline orchestrating detection, retrieval, and response generation."""

from dataclasses import asdict
from typing import List, Tuple

from rich.console import Console

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.detection.code_switch import detect_segments
from src.retrieval.index_builder import query_index

console = Console()


def summarize_segments(segments: List[Tuple[str, str]]) -> str:
    return " | ".join(f"[{lbl}] {txt}" for txt, lbl in segments)


def build_prompt(query: str, segments: List[Tuple[str, str]], retrieved: dict) -> str:
    """Construct a bilingual-aware prompt with citations."""
    seg_summary = summarize_segments(segments) if segments else "n/a"
    context_lines = []
    for i, (doc, meta) in enumerate(
        zip(retrieved.get("documents", [[]])[0], retrieved.get("metadatas", [[]])[0])
    ):
        title = meta.get("title", "")
        url = meta.get("url", "")
        lang = meta.get("language", "")
        citation = f"[{i+1}]"
        context_lines.append(f"{citation} ({lang}) {title} {url}\n{doc}")

    context_block = "\n\n".join(context_lines)
    prompt = (
        f"User query (code-switched possible): {query}\n"
        f"Detected segments: {seg_summary}\n\n"
        f"Context passages:\n{context_block}\n\n"
        "Respond concisely using the same language mix the user used. "
        "Cite supporting passages with [number] markers."
    )
    return prompt


def call_local_llm(prompt: str, model: str) -> str:
    """Call a local LLM via Ollama; fallback to placeholder if unavailable."""
    try:
        from ollama import Client

        client = Client()
        response = client.chat(model=model, messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        console.log(f"Ollama call failed ({exc}); returning placeholder.")
        return f"[Placeholder answer; local LLM unavailable]\n\n{prompt}"


def run_rag(query: str, config: PipelineConfig = DEFAULT_CONFIG) -> str:
    """End-to-end RAG execution for a single query."""
    console.log("Config", asdict(config))

    segments = detect_segments(query.split())
    console.log(f"Code-switch segments: {summarize_segments(segments)}")

    console.log("Querying FAISS index")
    results = query_index(
        query=query,
        index_path=config.paths.faiss_index_path,
        metadata_path=config.paths.metadata_json,
        embedding_model=config.retrieval.embedding_model,
        top_k=config.retrieval.top_k,
    )

    prompt = build_prompt(query, segments, results)
    answer = call_local_llm(prompt, model=config.generation_model)
    console.log("Generated answer")
    return answer


__all__ = ["run_rag"]
