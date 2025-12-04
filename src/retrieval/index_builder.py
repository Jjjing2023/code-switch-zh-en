"""Build and query a FAISS index for bilingual passages."""

from pathlib import Path
from typing import Dict, List, Tuple

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def _normalize(vecs: np.ndarray) -> np.ndarray:
    """L2 normalize embeddings for cosine similarity."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / norms


def build_index(
    passages: List[dict],
    index_path: Path,
    metadata_path: Path,
    embedding_model: str,
) -> None:
    """Encode passages and build a FAISS index with metadata."""
    model = SentenceTransformer(
        embedding_model, trust_remote_code=True, local_files_only=True, cache_folder=str(Path(embedding_model))
    )
    texts = [p["content"] for p in passages]
    ids = [str(p["id"]) for p in passages]

    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    embeddings = _normalize(embeddings.astype("float32"))

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    metadata = [
        {
            "id": pid,
            "title": p.get("title", ""),
            "language": p.get("language", ""),
            "url": p.get("url", ""),
            "content": p.get("content", ""),
        }
        for pid, p in zip(ids, passages)
    ]
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


def _load_index_and_metadata(index_path: Path, metadata_path: Path) -> Tuple[faiss.Index, List[Dict]]:
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata JSON not found at {metadata_path}")
    index = faiss.read_index(str(index_path))
    metadata = json.loads(metadata_path.read_text())
    return index, metadata


def query_index(
    query: str,
    index_path: Path,
    metadata_path: Path,
    embedding_model: str,
    top_k: int = 3,
) -> dict:
    """Query the FAISS index and return docs + metadata + scores."""
    index, metadata = _load_index_and_metadata(index_path, metadata_path)
    model = SentenceTransformer(
        embedding_model, trust_remote_code=True, local_files_only=True, cache_folder=str(Path(embedding_model))
    )
    q_embed = model.encode([query], convert_to_numpy=True)
    q_embed = _normalize(q_embed.astype("float32"))
    scores, idxs = index.search(q_embed, top_k)

    documents, metadatas, ids, score_list = [], [], [], []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        documents.append(meta.get("content", ""))
        metadatas.append(meta)
        ids.append(meta.get("id"))
        score_list.append(float(score))

    return {"documents": [documents], "metadatas": [metadatas], "ids": [ids], "scores": [score_list]}


__all__ = ["build_index", "query_index"]
