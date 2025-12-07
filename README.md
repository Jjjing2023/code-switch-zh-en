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
- `src/ui/streamlit_app.py` Streamlit UI.
- `scripts/`
  - `build_kb.py` seed a tiny KB.
  - `build_index.py` build the FAISS index.
  - `run_cli_demo.py` run the demo CLI.
  - `run_streamlit.py` launch the Streamlit UI.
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

## How to Test Locally (Streamlit UI)
1) Ensure Ollama is running and `qwen2.5` is pulled.
2) Optional: ingest TSV `PYTHONPATH=. python3 scripts/prepare_hk_doj.py` then rebuild index `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 -X faulthandler scripts/build_index.py`.
3) Launch UI: `PYTHONPATH=. python3 scripts/run_streamlit.py`
4) Open the Streamlit URL (printed in terminal), enter a query, and run.

## Evaluation
- Test set: `data/test_queries.csv` (15 bilingual/mixed queries).
- Run: `PYTHONPATH=. python3 scripts/evaluate_test_queries.py` (requires Ollama + FAISS index).
- Output: `data/eval_outputs.csv` with answers, references, and latency stats (mean/p50/p95).
- Note: Some gaps remain (e.g., insurance waivers, HK crime trend) if KB lacks those passages.

## Sample Queries
- “如何申请 OPT？需要哪些材料？”
- “What’s the step-by-step process for an F-1 student to apply for OPT?”
- “中英文混合：OPT 和 CPT 有什么区别？哪一个可以 full-time 工作？”
- “赴美留学签证面签要准备什么文件？”
- “How do I renew campus housing if I missed the spring deadline?”
- “Does my university health insurance allow waivers if I already have coverage?”
- “入学前需要哪些疫苗证明？MMR 和 Tdap 要带原件吗？”
- “How should I structure an English academic paper? Any tips for abstracts and methods?”
- “What’s the difference between grants, scholarships, and loans in financial aid offers?”
- “在香港法院中，中文审理的刑事案件有没有上升？”

## Next Steps
- Plug a real local LLM call in `src/rag/pipeline.py` (Ollama/vLLM/llama.cpp).
- Add a Streamlit UI in `src/ui/` to visualize detection, retrieval, and citations.
- Try stronger embeddings (e.g., `BAAI/bge-m3`) or query rewrite for tough mixed queries.
- Expand evaluation with bilingual queries; report Recall@K and groundedness (e.g., RAGAs). 

## Docker
- Build: `docker build -t code-switch-rag .`
- Run app (expects Ollama at 127.0.0.1:11434): `docker run --rm -p 8501:8501 code-switch-rag`
- Ollama on host: install/start Ollama on the VM, `ollama pull qwen2.5`, ensure port 11434 is reachable to the app container.
- Ollama in a sidecar container (example):
  - `docker run -d --name ollama -p 11434:11434 -v ollama:/root/.ollama ollama/ollama`
  - `docker exec -it ollama ollama pull qwen2.5`
  - Then run the app container pointing at the same host (localhost:11434).
- Entry script downloads the embedding model, builds the KB and FAISS index, runs a smoke eval, then launches Streamlit. Mount a Hugging Face cache if you want to reuse downloads: `-v ~/.cache/huggingface:/root/.cache/huggingface`.
