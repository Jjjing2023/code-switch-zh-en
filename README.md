# Code-Switching Detection (English-Chinese)

Natural language processing project to detect code-switch boundaries and identify languages in mixed English-Chinese social media text. Focused on token-level labeling with strong boundary accuracy and robustness to noisy, informal writing.

## Objective
- Build a neural sequence labeling system that tags each token with its language and flags switch boundaries.
- Optimize token-level F1 with special attention to minority-language tokens and boundary precision/recall.

## Background
Code-switching is common in multilingual communities but under-served by standard NLP pipelines. English-Chinese mixing combines different scripts and informal spellings, challenging tokenization, embeddings, and evaluation.

## Data
- LinCE benchmark (for baseline comparison; Eng-Es/Eng-Hi).
- SEAME corpus (Eng-Mandarin transcripts adapted for text).
- Custom English-Chinese social media sample (Twitter/Reddit) with anonymization and ethical review.
- Note: No datasets are committed to the repo; add them under `data/` with proper licenses.

## Technical Approach
- Preprocessing: mixed-script tokenization, social media normalization (hashtags, mentions, emojis), UTF-8 standardization, drop URLs and numeric-only tokens while keeping linguistic content.
- Class imbalance: focal/weighted loss, stratified batches by switch patterns, SMOTE-like sequence augmentation, synthetic switch examples at linguistically valid points.
- Modeling:
  - Primary: fine-tune mBERT or XLM-RoBERTa with a language-ID head.
  - Baselines: BiLSTM-CRF with multilingual embeddings; character CNN for script cues.
  - Ensemble: combine transformer outputs with rule-based script detection for stability.
- Training: efficient batching for 10K–100K tokens, gradient accumulation for large models, 5-fold stratified cross-validation.

## Evaluation
- Metrics: token-level precision/recall/F1 per language; boundary F1; confusion matrices for error patterns.
- Ablations: with/without character-level features, different embeddings, augmentation variants.
- Error analysis: focus on boundary failures and ambiguous tokens.

## Project Layout (planned)
- `data/` dataset storage (not tracked; see `data/README.md`).
- `notebooks/` exploratory analysis and prototyping.
- `src/` core library:
  - `preprocess/` tokenization and normalization.
  - `models/` transformer fine-tuning, BiLSTM-CRF, script detector.
  - `training/` training loops, losses, schedulers.
  - `eval/` metrics, confusion matrices, error reports.
- `scripts/` CLI entry points for training/eval/inference.
- `experiments/` configs and logs for runs.

Current scaffold includes empty folders with `.gitkeep` files and placeholder READMEs; start adding code in `src/` and scripts in `scripts/`.

## Setup
1) Install Python 3.10+.
2) Create and activate a virtualenv.
3) Install dependencies once `requirements.txt` is added (planned: PyTorch, transformers, sentencepiece, sklearn, seqeval, emoji, sacrebleu for eval).
4) Place or download datasets under `data/` following licensing rules.

## Next Steps
- Add data handling scripts and minimal preprocessing pipeline.
- Implement baseline BiLSTM-CRF and transformer fine-tuning script.
- Define experiment configs and logging to track cross-validation results.
