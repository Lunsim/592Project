#!/usr/bin/env bash
# FROZEN milestone pipeline (reproduces results/milestone/). New experiments use src/run.py.
# Resumable: finished cases in results/milestone/*.jsonl are skipped (no API calls if all are present).
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=results/milestone
python3 experiments/data/fix_case_text.py                       # data/original_split -> data/final_split
python3 experiments/medrag/milestone_before_fixes/run_baselines.py --mode llm --workers 12 > $OUT/log_llm.txt 2>&1 &
python3 experiments/medrag/milestone_before_fixes/run_baselines.py --mode rag --workers 12 --doc-filter medrag > $OUT/log_rag.txt 2>&1 &
python3 experiments/medrag/milestone_before_fixes/run_medrag.py              --workers 12 > $OUT/log_medrag.txt 2>&1 &
wait
python3 src/evaluate.py $OUT/llm_gpt-6-luna.csv $OUT/rag_gpt-6-luna_top1.csv $OUT/medrag_gpt-6-luna_top1.csv --out $OUT/scores.csv
python3 src/retrieval_recall.py --split dev --out $OUT/retrieval_recall.csv
