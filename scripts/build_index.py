"""Build a ChromaDB index from the knowledge base."""

from src.config import DEFAULT_CONFIG
from src.data.build_knowledge_base import load_knowledge_base
from src.retrieval.index_builder import build_index


def main() -> None:
    cfg = DEFAULT_CONFIG
    kb_df = load_knowledge_base(cfg.paths.knowledge_base_csv)
    passages = kb_df.to_dict(orient="records")
    build_index(
        passages=passages,
        persist_dir=cfg.paths.chroma_db_dir,
        collection_name="kb",
        embedding_model=cfg.retrieval.embedding_model,
    )
    print(f"Index built at {cfg.paths.chroma_db_dir}")


if __name__ == "__main__":
    main()
