# CSE 592 Project: KG-enhanced retrieval for diagnosis on DDXPlus

Research question: how much do similar-case retrieval and knowledge-graph (KG) knowledge each
contribute to LLM diagnosis, do errors come from retrieval or from reasoning, and can better
selection and use of evidence fix them? Model: GPT-6 Luna.

- Plan: `docs/EXPERIMENTS.md`
- Findings so far: `docs/FINDINGS.md`

## Layout

```
src/                        current pipeline (all new experiments)
  run.py                    ONE runner; every experiment is a set of switches (see below)
  llm.py                    OpenAI client: retries, chat + embedding caches, token usage
  data.py                   load a split (dev / balanced), case retrieval, oracle case
  kg.py                     MedRAG KG retrieval (port of the teammate's), oracle KG facts
  prompts.py                system prompts: original (milestone) and fixed
  parse.py                  answer classification and normalisation
  evaluate.py               L1/L2/L3 (MedRAG protocol, strict, normalised), McNemar, cost; summarize(split)
  analysis.py               failure analysis of the milestone runs (no API calls)
  retrieval_recall.py       case-retrieval Recall@K
  fix_case_text.py          builds data/final_split from data/original_split
  build_balanced_split.py   builds data/balanced_split from the raw DDXPlus files
  labels.py                 label normalisation
tests/
  check_milestone_prompts.py  src/run.py rebuilds the milestone prompts exactly (no API calls)
milestone/                  FROZEN milestone code (reproduces results/milestone/)
  run_milestone.sh, run_baselines.py, run_medrag.py
data/
  ddxplus/                  official evidence + condition definitions
  original_split/           source of the dev split (1000 train / 551 test)
  final_split/              DEV split (551 test, natural distribution) + its embedding caches
  balanced_split/           HELD-OUT split (343 test = 49 diseases x 7; 1000 train), seed 42
  archive/balanced_split_48/  earlier 48-disease balanced split (unused)
results/
  milestone/                milestone runs, scores.csv, retrieval_recall.csv, analysis/
  dev/<run>/  balanced/<run>/  new runs: config.json, predictions.jsonl, predictions.csv; summary.csv per split
  cache/                    LLM + embedding caches (re-running a config costs nothing)
docs/                       plan, findings, proposal and milestone PDFs
report/                     LaTeX reports
teammate/                   teammate's original code and outputs (unchanged)
```

## Running experiments

Needs Python 3 with `openai pandas numpy scipy tqdm nltk scikit-learn openpyxl tiktoken`, and
`OPENAI_API_KEY` in the environment or in `.env`.

```
python3 src/run.py --system {llm,rag,medrag} --split {dev,balanced} [switches]
  --prompt original|fixed        (default fixed)
  --input once|medrag            patient text once (default) or the milestone record format
  --case retrieved|oracle        Step A1
  --kg-evidence retrieved|oracle Step A2
  --case-k K --case-use compare  K retrieved cases + "compare with each" (C2)
  --retriever dense|tfidf        case retriever (R1)
  --case-select nearest|distinct best case per distinct diagnosis (R2)
  --kg repaired --kg-evidence candidates   KG facts for the retrieved diagnoses (R3)
  --samples N                    N answers per patient, majority vote
  --dry-run                      build prompts and report cache hits, no API calls
python3 -c "import sys; sys.path.insert(0,'src'); import evaluate; print(evaluate.summarize('dev', reference='medrag_fixed'))"
```

Run the TF-IDF top-5 Naive RAG comparison on the dev split (five nearest cases, no KG):

```
python3 src/run.py --system rag --prompt fixed --split dev --retriever tfidf --case-k 5 --case-use compare
```

The retrieval-depth ablation evaluates K=1, 3, 5, and 10 with the same prompt,
retriever, split, and comparison instruction. Append `--dry-run` to verify prompt
construction without API calls. Results are saved under `results/dev/` and can be
resumed from cached predictions.

Runs are resumable and cached. Reproduce the milestone with `milestone/run_milestone.sh`
(no API calls while `results/milestone/` is present).
