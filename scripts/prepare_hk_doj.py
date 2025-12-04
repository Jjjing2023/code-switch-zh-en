"""Convert data/HK-DOJ.tsv into KB rows and append to knowledge_base.csv.

Assumes TSV lines are: <english>\t<chinese>. Produces mixed-language passages.
"""

from pathlib import Path
from typing import List

import pandas as pd

from src.data.build_knowledge_base import save_knowledge_base


def load_existing_kb(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["id", "title", "language", "url", "content"])


def build_rows(tsv_path: Path, start_id: int, url: str) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t", header=None, names=["en", "zh"], on_bad_lines="skip")
    df = df.dropna()

    rows: List[dict] = []
    for i, row in enumerate(df.itertuples(index=False), start=0):
        content = f"EN: {row.en}\nZH: {row.zh}"
        rows.append(
            {
                "id": start_id + i,
                "title": "HK DOJ bilingual snippet",
                "language": "mixed",
                "url": url,
                "content": content,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    tsv_path = Path("data/HK-DOJ.tsv")
    kb_path = Path("data/knowledge_base.csv")
    url = "https://example.com/hk-doj"

    existing = load_existing_kb(kb_path)
    start_id = (existing["id"].max() + 1) if not existing.empty else 1

    new_rows = build_rows(tsv_path, start_id=start_id, url=url)
    combined = pd.concat([existing, new_rows], ignore_index=True)
    save_knowledge_base(combined, kb_path)
    print(f"Appended {len(new_rows)} rows from {tsv_path} to {kb_path} starting at id {start_id}.")


if __name__ == "__main__":
    main()
