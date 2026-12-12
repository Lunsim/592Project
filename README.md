# CSE 592 Project: Improving Retrieval-Augmented LLM Diagnosis (RC-RAG)

We study MedRAG-style retrieval-augmented LLM diagnosis on DDXPlus with GPT-6 Luna. First we find where MedRAG's errors come from: mainly case retrieval, not the LLM or the knowledge graph. Then we propose **Rerank-and-Compare RAG (RC-RAG)**: TF-IDF lexical case retrieval plus an instruction to compare the patient against the top 5 cases. With the same single LLM call, it gains +6.7 / +7.9 points over MedRAG on the natural / balanced splits.

- **Every number reported:** `results/paper/`, with an index in `results/paper/README.md`. Rebuild it with `python3 experiments/collect_results.py` (no API calls).
- **Code for each method:** `experiments/<method>/`, explained in `experiments/README.md`.

## Layout

```
src/                         shared pipeline (used by every experiment)
  run.py                     ONE runner for DDXPlus: every experiment is a set of switches
  llm.py                     OpenAI client: retries, chat + embedding caches, token usage
  data.py                    load a split; dense / TF-IDF case retrieval; oracle case
  kg.py                      MedRAG KG retrieval, repaired KG, oracle KG facts
  prompts.py                 system prompts (MedRAG's original and the fixed one)
  parse.py                   answer classification and normalisation
  evaluate.py                L1/L2/L3 accuracy, McNemar test, cost
  analysis.py                analyses on saved runs (KG hit rates, label-copy baseline, milestone formats)
  retrieval_recall.py        Recall@K of the dense case retriever
  labels.py                  label normalisation
experiments/                 one folder per method (see experiments/README.md)
  data/                      build the natural and balanced DDXPlus splits
  llm_only/  naive_rag/      baselines
  medrag/                    MedRAG, voting, oracle evidence, better KG; milestone_before_fixes/
  rc_rag/                    RC-RAG (ours), its ablations, KG added on top
  retrieval_analysis/        recall of six case retrievers, label-copy baseline
  symptom2disease/           all methods on a second, free-text dataset
  collect_results.py         every number -> results/paper/
  run_all.sh                 run everything
data/
  ddxplus/                   official evidence + condition definitions
  original_split/            source of the natural split
  final_split/               NATURAL split (551 test, DDXPlus distribution; pool 1,000)
  balanced_split/            BALANCED split (343 test = 49 diseases x 7; pool 1,000), seed 42
  symptom2disease/           second dataset (gretelai/symptom_to_diagnosis)
results/
  paper/                     ALL result tables in one folder (+ all_numbers.csv)
  dev/<run>/                 runs on the natural split (config.json, predictions.jsonl, predictions.csv)
  balanced/<run>/            runs on the balanced split
  symptom2disease/           second-dataset runs
  milestone/                 runs before the setup fixes
  cache/                     LLM + embedding caches (not in git)
docs/                        working notes (EXPERIMENTS.md, FINDINGS.md)
```

## Setup

You need Python 3 with `openai pandas numpy scipy tqdm nltk scikit-learn openpyxl tiktoken`, and `OPENAI_API_KEY` in the environment or in `.env`. Runs are resumable and cached; see `experiments/README.md` before running anything that calls the API.
