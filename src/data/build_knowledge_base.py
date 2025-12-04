"""Helpers to load or build a small bilingual knowledge base for retrieval."""

from pathlib import Path
from typing import Iterable, Set

import pandas as pd


def load_knowledge_base(csv_path: Path) -> pd.DataFrame:
    """Load the knowledge base CSV with required columns: id,title,content.

    Optional columns: language, url, source.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Knowledge base not found at {csv_path}")
    df = pd.read_csv(csv_path)
    required_cols: Set[str] = {"id", "title", "content"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Knowledge base missing columns: {missing}")
    return df


def build_from_iterable(rows: Iterable[dict]) -> pd.DataFrame:
    """Create a DataFrame from iterable rows of dictionaries."""
    return pd.DataFrame(list(rows))


def save_knowledge_base(df: pd.DataFrame, csv_path: Path) -> None:
    """Persist the knowledge base DataFrame to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


__all__ = ["load_knowledge_base", "build_from_iterable", "save_knowledge_base"]
