#!/usr/bin/env bash
# Retrieval analysis across methods (no LLM calls; cached embeddings only).
set -euo pipefail
cd "$(dirname "$0")/../.."
# Recall@1/3/5 of six case retrievers, both splits -> results/retriever_comparison.csv
python3 experiments/retrieval_analysis/retriever_comparison.py
# Copying the retrieved label without an LLM -> results/dev/R0_knn_baseline.csv
python3 -c "import sys; sys.path.insert(0, 'src'); import analysis; print(analysis.knn_baseline('dev'))"
# Recall@K and majority vote of MedRAG's dense retriever -> results/<split>/retrieval_recall.csv
python3 src/retrieval_recall.py --split dev
python3 src/retrieval_recall.py --split balanced
