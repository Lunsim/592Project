#!/usr/bin/env bash
# RC-RAG (ours): step 1 lexical (TF-IDF) case retrieval, step 2 compare the patient with the top k = 5 cases.
# Also its ablations and the KG added on top. Output: results/{dev,balanced}/<run name>/
set -euo pipefail
cd "$(dirname "$0")/../.."
run() { python3 src/run.py --prompt fixed "$@"; }   # add --dry-run to check prompts / cache misses
CMP="--case-use compare"   # the comparison instruction (step 2)

for split in dev balanced; do
  run --split $split --system rag --retriever tfidf --case-k 5 $CMP       # RC-RAG  -> rag_fixed_ret-tfidf_cases5_use-compare
  # ablations
  run --split $split --system rag --retriever tfidf                       # step 1 only: lexical retrieval, 1 case
  run --split $split --system rag --case-k 3 $CMP                         # step 2 only: compare 3 dense cases
  run --split $split --system rag --retriever tfidf --case-k 3 $CMP       # k = 3
  # MedRAG's KG added on top
  run --split $split --system medrag --retriever tfidf --case-k 3 $CMP    # k = 3 + KG
  run --split $split --system medrag --retriever tfidf --case-k 5 $CMP    # k = 5 + KG
done

# natural split only
run --split dev --system rag --case-k 5 $CMP                                        # step 2 only, 5 dense cases
run --split dev --system rag --retriever tfidf $CMP                                 # k = 1
run --split dev --system rag --retriever tfidf --case-k 10 $CMP                     # k = 10
run --split dev --system rag --retriever tfidf --case-k 5 $CMP --case-select distinct   # diverse candidates
run --split dev --system medrag --retriever tfidf --case-k 3 $CMP --kg repaired         # k = 3 + repaired KG
run --split dev --system medrag --retriever tfidf --case-k 5 $CMP --case-select distinct \
    --kg repaired --kg-evidence candidates                                               # diverse + their KG facts
