"""Build and query a small ChromaDB index for bilingual passages."""

from pathlib import Path
from typing import List

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer


def get_embedding_function(model_name: str):
    """Return a Chroma-compatible embedding function backed by SentenceTransformers."""
    model = SentenceTransformer(model_name)
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name, model=model)


def build_index(
    passages: List[dict],
    persist_dir: Path,
    collection_name: str = "kb",
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
):
    """Create and persist a Chroma collection from passage dicts."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    embed_fn = get_embedding_function(embedding_model)
    collection = client.get_or_create_collection(name=collection_name, embedding_function=embed_fn)

    if passages:
        ids = [str(p["id"]) for p in passages]
        docs = [p["content"] for p in passages]
        metadatas = [{"title": p.get("title", ""), "language": p.get("language", "unknown")} for p in passages]
        collection.upsert(ids=ids, documents=docs, metadatas=metadatas)
    return collection


def query_index(
    query: str,
    persist_dir: Path,
    collection_name: str = "kb",
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    top_k: int = 3,
):
    """Query an existing Chroma collection and return top-k documents with metadata."""
    client = chromadb.PersistentClient(path=str(persist_dir))
    embed_fn = get_embedding_function(embedding_model)
    collection = client.get_or_create_collection(name=collection_name, embedding_function=embed_fn)
    results = collection.query(query_texts=[query], n_results=top_k)
    return results


__all__ = ["build_index", "query_index", "get_embedding_function"]
