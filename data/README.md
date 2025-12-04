# Data Directory

Add datasets here (not tracked by git). Current placeholders:
- `knowledge_base.csv`: bilingual passages for retrieval (headers: id,title,language,url,content).
- `faiss.index`: FAISS vector index (generated).
- `metadata.json`: per-vector metadata (generated).
- `HK-DOJ.tsv`: bilingual EN/ZH lines (English <tab> Chinese) that can be ingested via `scripts/prepare_hk_doj.py`.

For larger experiments, keep provenance and licenses noted here. Do not commit private or proprietary data. 
