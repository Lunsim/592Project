#!/usr/bin/env bash
# MedRAG analyses (no LLM calls; cached embeddings only).
set -euo pipefail
cd "$(dirname "$0")/../.."
# KG retriever hit@1 / hit@3 (MedRAG's 37.6%, repaired "profile" 55.2%) -> results/dev/kg_retrieval_hits.csv
python3 -c "import sys; sys.path.insert(0, 'src'); import analysis; print(analysis.kg_hits('dev'))"
# Answer formats before the setup fixes (8-11% unscorable) -> results/milestone/analysis/
python3 src/analysis.py failures
