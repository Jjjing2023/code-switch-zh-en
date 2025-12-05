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


def infer_target_language(segments: List[Tuple[str, str]]) -> str:
    """Infer dominant language from segments and characters; default to English."""
    counts = {"en": 0, "zh": 0}
    cjk_chars = 0
    latin_chars = 0
    for txt, lbl in segments:
        if lbl in counts:
            counts[lbl] += 1
        for ch in txt:
            if "\u4e00" <= ch <= "\u9fff":
                cjk_chars += 1
            elif ch.isalpha():
                latin_chars += 1
    # Prefer character majority, then token counts, then default English
    if cjk_chars > latin_chars:
        return "Chinese"
    if latin_chars > cjk_chars:
        return "English"
    return "Chinese" if counts["zh"] > counts["en"] else "English"


def build_prompt(
    query: str,
    segments: List[Tuple[str, str]],
    retrieved: dict,
    target_language: str | None = None,
) -> str:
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
    target_lang = target_language or infer_target_language(segments)
    prompt = (
        f"User query (code-switched possible): {query}\n"
        f"Detected segments: {seg_summary}\n\n"
        f"Context passages:\n{context_block}\n\n"
        f"Respond concisely in {target_lang}. Include [number] citations that match the context passages."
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


def format_references(retrieved: dict, max_chars: int = 200, show_url: bool = False) -> str:
    """Human-readable reference list mapping [n] to title + content snippet (optionally URL)."""
    docs = retrieved.get("documents", [[]])[0]
    metas = retrieved.get("metadatas", [[]])[0]
    lines = []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        num = i + 1
        title = meta.get("title", "")
        lang = meta.get("language", "")
        snippet = doc.replace("\n", " ").strip()
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars].rstrip() + "..."
        if show_url and meta.get("url"):
            line = f"[{num}] ({lang}) {title} — {snippet} ({meta.get('url')})"
        else:
            line = f"[{num}] ({lang}) {title} — {snippet}"
        lines.append(line)
    return "\n".join(lines)


def run_rag(
    query: str,
    config: PipelineConfig = DEFAULT_CONFIG,
    target_language: str | None = None,
) -> Tuple[str, dict]:
    """End-to-end RAG execution for a single query.

    Returns:
        answer: generated text
        retrieved: dict with documents/metadatas/ids/scores for downstream display
    """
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

    prompt = build_prompt(query, segments, results, target_language=target_language)
    answer = call_local_llm(prompt, model=config.generation_model)
    console.log("Generated answer")
    return answer, results


__all__ = ["run_rag", "format_references"]
