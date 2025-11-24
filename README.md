# Code-Switch Aware RAG (English–Chinese)

Lightweight retrieval-augmented generation system for mixed English–Chinese queries. The pipeline uses rule-based code-switch detection, a small bilingual knowledge base, multilingual embeddings for retrieval, and a local/API LLM for generation.

## Objective
- Build an end-to-end demo that detects code-switching, retrieves bilingual passages, and generates grounded answers.
- Keep the stack lightweight enough to implement and iterate within ~2 weeks.

## Components
- **Code-switch detection:** Unicode/token rules to tag tokens as `en`, `zh`, or `other`.
- **Knowledge base:** 50–100 bilingual/code-switched passages stored in `data/knowledge_base.csv`.
- **Retrieval:** Multilingual sentence embeddings (e.g., paraphrase-multilingual-MiniLM-L12-v2) indexed with ChromaDB.
- **Generation:** Local or API-hosted LLM consumes query + retrieved passages to respond in the appropriate language mix (placeholder generator stub included).

## Workflow
1) Tokenize and label query tokens (English/Chinese/other).
2) Embed the full query and retrieve top-k passages from Chroma.
3) Build a prompt with query + retrieved context.
4) Generate an answer (currently stubbed; plug in your LLM).

## Project Layout
- `data/` bilingual knowledge base and ChromaDB storage (`knowledge_base.csv`, `chroma_db/`).
- `src/`
  - `config.py` global paths and model configs.
  - `data/build_knowledge_base.py` load/save helpers for the KB.
  - `detection/code_switch.py` rule-based language tagging.
  - `retrieval/index_builder.py` Chroma index build/query.
  - `rag/pipeline.py` end-to-end pipeline with placeholder generation.
  - `ui/cli_demo.py` CLI interface.
- `scripts/`
  - `build_kb.py` seed a tiny KB.
  - `build_index.py` build the Chroma index.
  - `run_cli_demo.py` run the demo CLI.
- `requirements.txt` Python dependencies.

## Quickstart
1) `python3 -m venv .venv && source .venv/bin/activate`
2) `pip install -r requirements.txt`
3) `python scripts/build_kb.py`  # seed KB
4) `python scripts/build_index.py`  # build Chroma index
5) `python scripts/run_cli_demo.py "如何申请 OPT？"`  # run the demo

## Next Steps
- Swap the placeholder generator in `src/rag/pipeline.py` for a real LLM call.
- Add a simple UI (Streamlit/web) in `src/ui/`.
- Expand evaluation with a small set of bilingual test queries and measure retrieval quality. 
