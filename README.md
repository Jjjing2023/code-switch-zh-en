# Code-Switch Aware RAG (English–Chinese)

Lightweight retrieval-augmented generation system for mixed English–Chinese queries. The pipeline uses rule-based code-switch detection, a small bilingual knowledge base, multilingual embeddings for retrieval, and a local/API LLM for generation.

## Objective
- Build an end-to-end demo that detects code-switching, retrieves bilingual passages, and generates grounded answers.
- Keep the stack lightweight enough to implement and iterate within ~2 weeks.

## Components
- **Code-switch detection:** Unicode/token rules to tag tokens as `en`, `zh`, or `other`.
- **Knowledge base:** 50–100 bilingual/code-switched passages stored in `data/knowledge_base.csv`.
- **Retrieval:** Multilingual sentence embeddings (default: `Alibaba-NLP/gte-multilingual-base`) indexed with FAISS; metadata stored in `metadata.json`.
- **Generation:** Local LLM via Ollama/vLLM consumes query + retrieved passages to respond in the appropriate language mix (placeholder falls back if LLM unavailable).

## Workflow
1) Tokenize and label query tokens (English/Chinese/other).
2) Embed the full query and retrieve top-k passages from FAISS.
3) Build a prompt with query + retrieved context.
4) Generate an answer (currently stubbed; plug in your LLM).

## Project Layout
- `data/` bilingual knowledge base and FAISS artifacts (`knowledge_base.csv`, `faiss.index`, `metadata.json`).
- `src/`
  - `config.py` global paths and model configs.
  - `data/build_knowledge_base.py` load/save helpers for the KB.
  - `detection/code_switch.py` rule-based language tagging.
  - `retrieval/index_builder.py` FAISS index build/query.
  - `rag/pipeline.py` end-to-end pipeline with Ollama-backed generation stub.
  - `ui/cli_demo.py` CLI interface.
- `scripts/`
  - `build_kb.py` seed a tiny KB.
  - `build_index.py` build the FAISS index.
  - `run_cli_demo.py` run the demo CLI.
- `requirements.txt` Python dependencies.

## Quickstart
1) `python3 -m venv .venv && source .venv/bin/activate`
2) `pip install -r requirements.txt`
3) `python scripts/build_kb.py`  # seed KB
4) `python scripts/build_index.py`  # build FAISS index
5) Start your local LLM (e.g., `ollama run qwen2.5`).
6) `python scripts/run_cli_demo.py "如何申请 OPT？"`  # run the demo

## How to Test Locally (RAG CLI)
1) Ensure Ollama is running and the model is pulled: `brew services start ollama && ollama pull qwen2.5`.
2) (Optional) Ingest HK-DOJ TSV into the KB: `PYTHONPATH=. python3 scripts/prepare_hk_doj.py`.
3) Rebuild the FAISS index (limits threads to avoid BLAS issues): `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 -X faulthandler scripts/build_index.py`.
4) Run the CLI demo with retrieval+generation:  
   `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 scripts/run_cli_demo.py "如何申请 OPT？"`
5) Expect a bilingual answer with citations like `[1]` tied to retrieved passages.

## Next Steps
- Plug a real local LLM call in `src/rag/pipeline.py` (Ollama/vLLM/llama.cpp).
- Add a Streamlit UI in `src/ui/` to visualize detection, retrieval, and citations.
- Try stronger embeddings (e.g., `BAAI/bge-m3`) or query rewrite for tough mixed queries.
- Expand evaluation with bilingual queries; report Recall@K and groundedness (e.g., RAGAs). 
