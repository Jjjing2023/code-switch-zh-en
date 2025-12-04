"""Build a FAISS index from the knowledge base."""

import os

# Limit threads to reduce chance of BLAS/OpenMP issues on macOS/ARM.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from src.config import DEFAULT_CONFIG
from src.data.build_knowledge_base import load_knowledge_base
from src.retrieval.index_builder import build_index


def main() -> None:
    cfg = DEFAULT_CONFIG
    kb_df = load_knowledge_base(cfg.paths.knowledge_base_csv)
    passages = kb_df.to_dict(orient="records")
    build_index(
        passages=passages,
        index_path=cfg.paths.faiss_index_path,
        metadata_path=cfg.paths.metadata_json,
        embedding_model=cfg.retrieval.embedding_model,
    )
    print(f"Index built at {cfg.paths.faiss_index_path}")


if __name__ == "__main__":
    main()
