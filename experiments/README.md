# Experiments

There is one folder per method; the shared pipeline is in `src/`. Every result table is collected into a single folder, `results/paper/`.

| Folder | Method / purpose | Runs it produces |
|---|---|---|
| `data/` | Build the two DDXPlus splits: natural (551 test) and balanced (343 test) | `data/final_split`, `data/balanced_split` |
| `llm_only/` | LLM-only: the case text, no evidence | `llm_fixed` |
| `naive_rag/` | Naive RAG: + the most similar patient (dense embedding) | `rag_fixed` |
| `medrag/` | MedRAG: + KG facts. Also voting, oracle evidence, better KG, the analyses, and the runs before the setup fixes (`milestone_before_fixes/`) | `medrag_fixed*` |
| `rc_rag/` | RC-RAG (ours): lexical retrieval + compare 5 cases, its ablations, and the KG added on top | `rag_fixed_ret-tfidf*`, `rag_fixed_cases*`, `medrag_fixed_ret-tfidf*` |
| `retrieval_analysis/` | Recall of six case retrievers; copying the retrieved label without an LLM | `results/retriever_comparison.csv`, `results/dev/R0_knn_baseline.csv` |
| `symptom2disease/` | All methods on a second, free-text dataset | `results/symptom2disease/` |
| `collect_results.py` | Collects every number into `results/paper/` (no API calls) | `results/paper/` |

Run everything with `bash experiments/run_all.sh`, or one method with `bash experiments/<method>/run.sh`.

## How a run works

Every DDXPlus LLM experiment is one call of `src/run.py` with a set of switches:

```
python3 src/run.py --split {dev,balanced} --system {llm,rag,medrag} [switches]
```

- **`dev` is the natural split.**
- **Output:** `results/<split>/<run name>/` holds `config.json`, `predictions.jsonl` and `predictions.csv`. The run name is built from the switches.
- **Model:** GPT-6 Luna, one call per patient. The API key is read from `.env`.
- **Caching:** API answers are cached in `results/cache/`. Re-running a finished run on the same machine makes no API calls.
- **Dry run:** `--dry-run` builds all the prompts and reports how many calls are not cached, without calling the API.
- **Cache is per machine.** It is not in git. Four natural-split RC-RAG runs were made on the other team member's machine, so re-running them here would call the API: k = 5, k = 1, k = 10, and dense + compare 5. Their saved predictions are in `results/dev/`.

| Switch | Values | Meaning |
|---|---|---|
| `--system` | `llm`, `rag`, `medrag` | No evidence; retrieved cases; cases + KG facts |
| `--retriever` | `dense`, `tfidf` | MedRAG's embedding of the full record, or TF-IDF on the case text (RC-RAG step 1) |
| `--case-k` | K | Number of retrieved cases in the prompt |
| `--case-use` | `plain`, `compare` | MedRAG's wording, or the comparison instruction (RC-RAG step 2) |
| `--case-select` | `nearest`, `distinct` | Top-K cases, or the best case of each of K diagnoses (diverse candidates) |
| `--case` / `--kg-evidence` | `oracle` | The true disease's case / KG facts (oracle analysis) |
| `--kg` | `original`, `repaired` | MedRAG's released KG, or the repaired one |
| `--kg-topn`, `--kg-use` | 1/3, `hint`/`differential` | How many KG diseases are shown, and how |
| `--samples` | N | N answers per patient, majority vote |

## Notes

- **`medrag/milestone_before_fixes/`** is a frozen copy of the original MedRAG-style runners, used before the setup fixes. It reproduces `results/milestone/`, and `check_prompts_match.py` checks that `src/run.py` rebuilds those prompts exactly.
- **`retrieval_analysis/retriever_comparison.py`** reproduces the paper's dense, TF-IDF and BM25 recall exactly. Its Jaccard and RRF rows differ slightly (within about 1 point) from an earlier one-off computation, for example Jaccard R@1 is 96.6 vs 96.0 on the natural split. They do not change the ranking or any conclusion.
- **`symptom2disease/symptom2disease.py`** builds a split of 715 pool and 350 test patients, keeping near-duplicate descriptions on one side. It runs LLM-only, Naive RAG (dense), Lexical RAG and RC-RAG with the same prompt, and evaluates them. The data come from `gretelai/symptom_to_diagnosis` and are stored in `data/symptom2disease/`.
