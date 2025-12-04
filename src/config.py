"""Global configuration dataclasses for the code-switch RAG system."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Paths:
    root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = field(default_factory=lambda: Path("data"))
    knowledge_base_csv: Path = field(default_factory=lambda: Path("data/knowledge_base.csv"))
    faiss_index_path: Path = field(default_factory=lambda: Path("data/faiss.index"))
    metadata_json: Path = field(default_factory=lambda: Path("data/metadata.json"))


@dataclass
class RetrievalConfig:
    embedding_model: str = "models/paraphrase-multilingual-MiniLM-L12-v2"
    top_k: int = 3


@dataclass
class PipelineConfig:
    paths: Paths = field(default_factory=Paths)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation_model: str = "qwen2.5"  # for Ollama or local serving
    prompt_language_priority: List[str] = field(default_factory=lambda: ["auto"])


DEFAULT_CONFIG = PipelineConfig()


__all__ = ["Paths", "RetrievalConfig", "PipelineConfig", "DEFAULT_CONFIG"]
