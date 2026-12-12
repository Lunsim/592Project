#!/usr/bin/env bash
# Reproduce every result, then collect all tables into results/paper/.
# With results/cache/ present the LLM runs cost nothing; on a fresh checkout they call the API.
set -euo pipefail
cd "$(dirname "$0")"
bash llm_only/run.sh
bash naive_rag/run.sh
bash medrag/run.sh
bash rc_rag/run.sh
bash medrag/analyze.sh
bash retrieval_analysis/analyze.sh
bash symptom2disease/run.sh
python3 collect_results.py
