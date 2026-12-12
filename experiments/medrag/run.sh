#!/usr/bin/env bash
# MedRAG: Naive RAG's case + facts of one disease from MedRAG's knowledge graph (KG).
# All runs use the fixed prompt (setup fixes applied); milestone_before_fixes/ has the runs before them.
set -euo pipefail
cd "$(dirname "$0")/../.."
run() { python3 src/run.py --prompt fixed "$@"; }   # add --dry-run to check prompts / cache misses

# MedRAG                                                    -> medrag_fixed
run --split dev      --system medrag
run --split balanced --system medrag

# Compute control: 5 sampled answers, majority vote         -> medrag_fixed_n5
run --split dev --system medrag --samples 5

# Oracle evidence (uses the label; analysis only)
run --split dev --system medrag --case oracle               # true disease's case      -> medrag_fixed_case-oracle
run --split dev --system medrag --kg-evidence oracle        # true disease's KG facts  -> medrag_fixed_kgev-oracle

# Better KG retrieval (repaired KG, "profile" retriever)
run --split dev --system medrag --kg repaired                                    # -> medrag_fixed_kg-repaired
run --split dev --system medrag --kg repaired --kg-topn 3 --kg-use differential  # -> ..._top3_use-differential
