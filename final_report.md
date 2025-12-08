# Final Project Report  
## A Fully Local Code-Switch Aware Retrieval-Augmented Generation (RAG) System for English–Chinese Queries

**Tianjin Liu · Zhihao Zhang · Yutong Geng**  
liu.tianj@northeastern.edu  
zhang.zhihao1@northeastern.edu  
geng.yut@northeastern.edu  

**CS 6120 — Natural Language Processing**  
**Northeastern University**  
**December 7, 2025**

---

## Overview

This project builds a small Retrieval-Augmented Generation (RAG) system that works on mixed English–Chinese (code-switched) queries. The system first detects which parts of the query are English or Chinese, then retrieves relevant bilingual passages from a knowledge base using multilingual sentence embeddings and FAISS. Finally, it generates an answer with citations, using a local LLM (through Ollama or vLLM; in this repo the call is stubbed).

The repository includes the full RAG pipeline, a command-line demo, a basic Streamlit UI, and an evaluation script for testing the system on a small query set.

---

## Motivation and Impact

### Motivation

In many real-world bilingual communities, people naturally mix languages in one query, for example Chinese and English. However, most off-the-shelf RAG systems assume that the query is in a single language. When a query is code-switched, the retriever may pick documents in the wrong language or miss important context, which hurts grounding and correctness.

Typical examples include:
- international students asking about visas or school policies using English terms and Chinese explanation,
- staff in international offices,
- people living in bilingual legal or government environments.

A system that is aware of code-switching and tries to keep both languages in mind can reduce retrieval errors and produce answers that are easier to read and trust.

### Potential Impact

If we can better handle code-switched queries, we can:
- give more grounded answers,
- reduce hallucinations in multilingual settings,
- make RAG more practical for international students and bilingual users.

The design is modular: we separate detection, retrieval, and generation. This makes it easy to later swap in a better code-switch detector, a stronger embedding model, or a different local LLM without rewriting the whole system.

---

## Background and Related Work

Relevant areas of prior work include multilingual retrieval, code-switch detection, RAG, and groundedness evaluation.

Multilingual sentence encoders (e.g., multilingual SentenceTransformers and BGE models) map texts from different languages into a shared embedding space for nearest-neighbor retrieval. Code-switch detection can be done with either ML-based models or heuristic rules; for Chinese vs. Latin-script mixing, Unicode-level heuristics often provide strong baselines without labeled data.

Retrieval-Augmented Generation combines a retriever with a generator to produce fluent and grounded answers. Modern RAG systems emphasize citation and factuality to reduce hallucination.

In this project:
- SentenceTransformer multilingual models are used for embeddings in `src/retrieval/index_builder.py`.
- FAISS is used for fast nearest-neighbor retrieval with index and metadata stored under `data/`.
- A rule-based token-level code-switch detector is implemented in `src/detection/code_switch.py`.

---

## Modeling Methodology

### Goal

Our goal is to produce grounded, bilingual answers for code-switched queries using a simple but modular pipeline:

```
detection → retrieval → prompt construction → generation
```

---

### Pipeline Components

**Detection.**  
`src/detection/code switch.py` uses Unicode and token-level rules to tag tokens as `en`, `zh`, or `other`. Tokens are grouped into continuous language segments to create a rough language profile of the query.

**Knowledge Base.**  
`data/knowledge base.csv` stores bilingual and code-switched passages. Scripts in `src/data` and `scripts/build kb.py` clean documents, chunk them, and write them into the knowledge base.

**Retrieval.**  
`src/retrieval/index builder.py` uses a SentenceTransformer embedding model (default: `Alibaba-NLP/gte-multilingual-base`). All embeddings are L2-normalized and indexed with FAISS using inner-product similarity, which corresponds to cosine similarity after normalization.

**Prompting and Generation.**  
`src/rag/pipeline.py` builds a prompt that includes the query, detected language segments, and top-k retrieved passages with numeric citations. A wrapper function `call local llm` formats the prompt for a local LLM via Ollama. If no local LLM is running, a placeholder answer is returned.

---

## Design Decisions and Robustness

**Class Imbalance.**  
To avoid dominance by a small number of long documents, all texts are chunked into standardized lengths. Each passage is labeled with a language tag so that retrieval can later be filtered or re-ranked if needed. Planned per-language Recall@K analysis helps ensure that improvements are not driven only by majority-language queries.

**Overfitting and Data Leakage.**  
The generator is not trained on the knowledge base; retrieval simply returns existing passages. Test queries are held out from the KB construction process, and exact duplicates are avoided. If any learning-based re-ranking is added in the future, cross-validation and augmentation would be used.

---

## Dataset and Data Analysis

### Data Source

The knowledge base in this project can be built from the HK-DOJ Chinese–English Parallel Corpus (a TSV of aligned English/Chinese press-release pairs). A subset of the raw corpus is included in the repository as `data/HK-DOJ.tsv`.

`scripts/prepare_hk_doj.py` converts each TSV line into a mixed-language KB row and appends it to `data/knowledge_base.csv`. The project also ships with a small demo KB created by `scripts/build_kb.py`.

Longer documents can be segmented into ~300-token passages using the utilities in `src/data/build_knowledge_base.py` (the chunker approximates 1 token ≈ 4 characters), but `prepare_hk_doj.py` does not invoke the chunker by default. The KB CSV is consumed by `scripts/build_index.py` to create the FAISS index used at retrieval time.

The original corpus is available from the provider; please follow the dataset's distribution/license terms when reusing it.

---

## Evaluation and Analysis

### Evaluation Harness

Evaluation is performed using `scripts/evaluate_test_queries.py` on a test set of 14 bilingual or mixed-language queries stored in `data/test_queries.csv`. The script produces `data/eval_outputs.csv` and computes:

- Recall@1/3/5,
- citation correctness,
- end-to-end latency (mean, p50, p95),
- and logs references for manual groundedness inspection.

---

### Evaluation Results

| Metric                    | Value              |
|---------------------------|--------------------|
| Recall@1 (mean)           | 0.857 (85.7%)      |
| Recall@3 (mean)           | 1.000 (100.0%)     |
| Recall@5 (mean)           | 1.000 (100.0%)     |
| Citation OK rate          | 1.000 (100.0%)     |
| Latency mean (s)          | 2.118              |
| Latency p50 (s)           | 1.702              |
| Latency p95 (s)           | 4.004              |

**Table 1:** Aggregated evaluation results over 14 mixed-language test queries.

---

### Why These Metrics

Recall@K measures whether relevant passages are retrieved. Citation correctness verifies that the model actually uses retrieved passages. Latency reflects real-time usability.

---

### Planned Analyses

Future analysis includes per-language Recall@K, embedding ablations, reranking, query rewrite, and human groundedness evaluation.

---

## Implementation and Reproducibility

### Repository Layout

- `src/detection/code switch.py`: language detection  
- `src/data/build knowledge base.py`: KB construction  
- `src/retrieval/index builder.py`: embeddings and FAISS  
- `src/rag/pipeline.py`: end-to-end pipeline  
- `scripts/`: KB build, index build, CLI demo, Streamlit UI, evaluation  

---

### Quick Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_kb.py
python scripts/build_index.py
python scripts/run_cli_demo.py "OPT"
python scripts/evaluate_test_queries.py
```

---

### Dockerization and Reproducibility

The project is containerized using Docker. The provided Dockerfile installs all Python dependencies, sets the runtime environment, and copies the repository into the image. The default entrypoint script `scripts/docker_entrypoint.sh` then:

- ensures that the multilingual embedding model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` is downloaded into the `models/` directory;
- builds the knowledge base and FAISS index by running `scripts/build_kb.py` and `scripts/build_index.py`;
- runs `scripts/evaluate_test_queries.py` as an optional smoke test; and
- launches the Streamlit user interface via `scripts/run_streamlit.py`.

With this setup, the data preparation, indexing, and UI components can be reproduced on any machine with a single Docker build-and-run workflow. End-to-end answer generation uses the `call_local_llm` wrapper in the pipeline, which can connect to a locally running LLM service (e.g., Ollama) if available, but the container itself does not start an LLM by default.

---

## Limitations

The current knowledge base and test set are relatively small, so the reported evaluation results should be interpreted as preliminary.

---

## Future Work

Short-term work includes expanding the test set and automating result tables. Medium-term work adds learned detectors, rerankers, and prompt optimization. Long-term work focuses on building large domain-specific bilingual KBs and real deployments.

---

## Conclusion

This project implements a complete code-switch aware RAG system for English–Chinese queries. It demonstrates how simple language-aware preprocessing combined with multilingual retrieval can improve grounding and extensibility. Future work mainly targets scale, stronger models, and broader evaluation.
