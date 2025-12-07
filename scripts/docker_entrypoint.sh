#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="models/paraphrase-multilingual-MiniLM-L12-v2"

echo "==> Ensuring embedding model at ${MODEL_DIR}"
if [ ! -d "${MODEL_DIR}" ]; then
  python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                  local_dir="models/paraphrase-multilingual-MiniLM-L12-v2",
                  local_dir_use_symlinks=False)
print("Model downloaded.")
PY
else
  echo "Model already present."
fi

echo "==> Building knowledge base"
python3 scripts/build_kb.py
echo "==> Building FAISS index"
python3 scripts/build_index.py

echo "==> (Optional) Smoke eval"
python3 scripts/evaluate_test_queries.py || true

echo "==> Launching Streamlit UI"
exec python3 scripts/run_streamlit.py
