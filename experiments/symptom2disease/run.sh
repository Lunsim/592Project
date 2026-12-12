#!/usr/bin/env bash
# Section 3 of results/paper: the same methods on a second dataset with free-text symptoms
# (Symptom2Disease, 22 diagnoses; report/symptom2disease in the main branch). ~1,400 LLM calls if not cached.
# Data: data/symptom2disease/{train,test}.jsonl from huggingface.co/datasets/gretelai/symptom_to_diagnosis
set -euo pipefail
cd "$(dirname "$0")/../.."
S2D=experiments/symptom2disease/symptom2disease.py
python3 $S2D split                     # 715 pool / 350 test, near-duplicates kept on one side (no API)
python3 $S2D recall                    # dense vs TF-IDF Recall@K (embedding calls only)
for system in llm rag-dense rag-tfidf rc-rag; do
  python3 $S2D run $system             # one LLM call per test patient
done
python3 $S2D eval                      # accuracy, McNemar, tokens -> results/symptom2disease/summary.json
