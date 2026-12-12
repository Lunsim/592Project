#!/usr/bin/env bash
# Naive RAG: + the single most similar pool patient, by MedRAG's dense embedding of the full record.
# Output: results/{dev,balanced}/rag_fixed/
set -euo pipefail
cd "$(dirname "$0")/../.."
run() { python3 src/run.py --prompt fixed "$@"; }   # add --dry-run to check prompts / cache misses

run --split dev      --system rag
run --split balanced --system rag
