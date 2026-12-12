# Experiment plan (final report)

Evidence for every claim below is in `docs/FINDINGS.md`.

## Our research question (from the milestone)

> We measure how much **similar-case retrieval** and **KG knowledge** each contribute to diagnostic accuracy, identify whether errors come from **retrieval or from reasoning**, and propose extensions to how retrieved evidence is **selected and used**.

| | Question | Answered in |
|---|---|---|
| **RQ1** | How much do retrieved cases and the KG each add? | Part 1 |
| **RQ2** | Do errors come from retrieval (wrong evidence) or reasoning (right evidence, wrong answer)? | Part 2, step A |
| **RQ3** | Can better selection and use of evidence fix those errors? | Part 2, steps B–C |

---

## Part 1: Fix MedRAG, so the comparison is fair → answers RQ1

MedRAG as released has problems that make any comparison unreliable.

| Problem | Effect | Fix | Status |
|---|---|---|---|
| Training cases embedded by file path | Case retrieval was random (2% Recall@1) | Embed the case contents | done |
| Prompt contradicts itself, allows several or hedged answers, uses odd label spellings | 8–11% of answers unscorable, unequally across systems | Fixed prompt (`src/prompts.py`) | written |
| *Localized edema* missing from the label list and the metric | 16 patients can never be answered | Add it to both, under Organ Systems / cardiovascular_system (agreed) | done (`DIAG2CAT_49` in `src/evaluate.py`) |
| Input format: the patient record repeated the same text across several fields plus raw codes | About 1,820 input tokens per patient instead of about 250 | Send the case text once (`--input once`, default) | done. Input tokens per case: LLM-only 2,454 → 1,086, Naive RAG 3,341 → 1,373 |
| Metric only reads one exact format | Correct answers scored wrong | Score raw (comparable with the paper) **and** normalised (`src/parse.py`) | done |

**Runs:** LLM-only, Naive RAG and MedRAG, all with the fixed prompt. (3 runs)

**What we report:**

| System | Case retrieval | KG | Tells us |
|---|---|---|---|
| LLM-only | no | no | the model alone |
| Naive RAG | yes | no | contribution of retrieved cases (vs LLM-only) |
| MedRAG | yes | yes | contribution of the KG (vs Naive RAG) |

**What we expect, from the saved runs:** retrieved cases add about 6 points (significant); the KG adds about 0 (not significant).

---

## Part 2: Improve on MedRAG

### Step A: Find out where the errors come from → answers RQ2

We give the model **perfect evidence** ("oracle") and see how much accuracy rises.
- **Oracle evidence helps a lot:** the errors come from **retrieval** (the model was given the wrong evidence).
- **Oracle evidence does not help:** the errors come from **reasoning** (the model fails even with the right evidence).

| Run | Evidence given | Compare with | Question |
|---|---|---|---|
| A1 Oracle case | a training case **of the true disease** + MedRAG's KG hint | MedRAG | Is case retrieval the bottleneck? (top-1 case is wrong for 19% of patients) |
| A2 Oracle KG | the retrieved case + KG facts **of the true disease** | MedRAG | Is KG retrieval the bottleneck? (KG hint is wrong for 63% of patients) |

(2 runs)

**What we already know (FINDINGS.md section 3):** even when MedRAG's KG hint happens to be right, the answer barely changes. A2 tests this properly on all patients. A likely second cause is that the KG content itself is poor: mostly per-patient pain scores, with duplicate nodes (FINDINGS.md section 5).

### Step B: Improve how evidence is selected (retrieval) → RQ3

This targets whichever bottleneck step A finds. For the KG, the plan:

1. **Repaired KG:**
   - merge duplicate disease nodes;
   - give all 49 diseases a category;
   - replace per-patient pain scores with each disease's symptoms and history from DDXPlus's `release_conditions.json`.
2. **Better KG retriever:**
   - match the patient's symptoms one by one, not the whole case as one vector;
   - give less weight to facts shared by many diseases.

We first compare retrievers by **how often they find the true disease** (hit@1, hit@3). That uses embeddings only, no LLM calls. Then only the best one runs end to end.

**Runs:** B1 = MedRAG with the repaired KG and the better retriever, compared with MedRAG. (1 run)

### Step C: Improve how evidence is used (reasoning) → RQ3

- **C1 Top-3 differential:** instead of one KG disease (often wrong), give the 3 most likely diseases from the KG, the facts that tell them apart, and an instruction to check each against the patient.
- **Compare with:** B1 (same KG, same retriever, only the use changes). (1 run)

**Only if A1 shows case retrieval is a big bottleneck:** C2 = give the top-3 retrieved cases and ask the model to compare them with the patient. (1 run, optional)

**Retrieval-depth ablation:** hold the fixed prompt, TF-IDF retriever, dev split,
and case-comparison instruction constant; vary only K across 1, 3, 5, and 10.
All four runs completed on the 551-case dev split. L3 accuracy was 87.84%,
89.47%, 90.38%, and 90.93%, respectively. Average prompt-plus-completion tokens
per case were 2,356, 2,926, 3,477, and 4,861. Each run significantly exceeded
MedRAG on paired L3 accuracy (McNemar p < 0.001). The increase from top-5 to
top-10 was not significant (p = 0.607), despite the higher token cost; top-5 is
the practical default based on this dev-set trade-off.

### Step D: Check the improvement is real

| Check | Why | Runs |
|---|---|---|
| **Same compute:** Naive RAG sampled 5 times, majority vote | All our methods use 1 LLM call per patient. This shows what extra compute alone buys, and how much results vary between runs. | 1 |
| **Held-out data:** LLM-only, Naive RAG, MedRAG and our best version on the balanced 336-case split | Steps A–C are chosen on the 551-case split; this confirms the result on data we didn't tune on. | 4 |

Every table also reports LLM calls and tokens per patient, plus a McNemar significance test.

D1 was run on MedRAG (5 answers, vote) rather than Naive RAG, so the compute control is on the system we compare against.

### Step R: Better case retrieval (reranking) and candidate use → RQ3 (added after Step D2)

Why: D2 showed about two-thirds of the remaining errors are patients with no correct case in the top 3. A no-API
check found TF-IDF on the case text puts the right disease first for 96.6% (dev), vs 81.1% for MedRAG's dense retriever.
This is the proposal's "hybrid retrieval and reranking" item.

| ID | Change | Baseline |
|---|---|---|
| R0 | label of nearest case, no LLM (floor) | — |
| R1a | Naive RAG with TF-IDF retrieval | Naive RAG |
| R1 | C2 (3 cases + compare) with TF-IDF retrieval | C2 |
| R2 | best case for each of 5 distinct diagnoses | R1 |
| R3 | R2 + repaired-KG facts for those 5 candidates | R2 |

## Run status and headline results (L3, strict; details in FINDINGS.md)

| Step | Run | dev | held-out | Status |
|---|---|---|---|---|
| Part 1 | LLM-only / Naive RAG / MedRAG | 74.23 / 82.21 / 83.67 | 78.13 / 86.59 / 85.13 | done |
| A | oracle case / oracle KG | 88.38 / 88.02 | — | done |
| B | B1 repaired KG + profile retriever | 82.94 | — | done |
| C | C1 top-3 KG differential / C2 3 cases + compare | 81.85 / 84.57 | — / 87.17 | done |
| D | D1 MedRAG vote@5 | 83.30 | — | done |
| R | R0 TF-IDF 1-NN (no LLM) | 96.55 | 99.13 | done |
| R | R1a / **R1** | 87.30 / **89.47** | 90.67 / **93.88** | done |
| R | R2 / R3 | 87.11 / 87.11 | — | done |
| R | Depth k=1/3/5/10 (TF-IDF + compare) | 87.84 / 89.47 / 90.38 / 90.93 | — / 93.88 / 93.00 / — | done |

---

## Budget

| Part | Runs |
|---|---|
| Part 1: fixed MedRAG and baselines | 3 |
| Step A: oracles | 2 |
| Steps B and C: improvements | 2 (+1 optional) |
| Step D: compute check and held-out | 5 |
| **Total** | **15–16 runs**, about 10 min each (including optional runs and the retrieval-depth ablation) |

Each run with API calls is confirmed with the user first.

## Dropped from the milestone plan

| Dropped | Reason |
|---|---|
| JSON-output extension (old E3) | Formatting is a MedRAG bug, so it is now fixed in Part 1. It is not a research extension. |
| Sweep over the number of retrieved cases (old E2) | Replaced by one oracle test (A1). C2 runs only if case retrieval turns out to matter. |
| Leave-one-out ablation, KG-only run, grids of retrievers | Each step above already changes one thing against a named baseline. |

## Code status (no API calls used so far)

| Module | Role | Status |
|---|---|---|
| `src/llm.py` | OpenAI client: retries, chat and embedding caches (`results/cache/`), token usage | done |
| `src/data.py` | Loads either split (same file format); case retrieval; oracle case | done |
| `src/kg.py` | Port of the teammate's KG retriever; oracle KG facts | done. Formatting verified; the retriever needs 551 embedding calls to verify against the milestone KG choices |
| `src/prompts.py` | Original and fixed system prompts | done |
| `src/parse.py` | Classify and normalise answers | done |
| `src/run.py` | One runner: `--system --prompt --case --kg-evidence --samples --split --dry-run` | done. Rebuilds all 551 milestone prompts exactly (0 mismatches, 3 systems) |
| `src/evaluate.py` | 49-label table, `score_run`, McNemar, `summarize(split)` → `results/<split>/summary.csv` | done |
| `experiments/data/build_balanced_split.py` | Held-out split: 343 cases (49 × 7) and a 1,000-case pool, dev format | done. The old 48-disease split is kept as `data/archive/balanced_split_48` |

## Decisions log

- **Localized edema category:** Organ Systems / cardiovascular_system (agreed with the team).
- **Scoring tables:** old runs keep MedRAG's 48-label table (`DIAG2CAT`), so the milestone numbers are reproducible. New runs use `DIAG2CAT_49`.

## Final report outline (replaces the milestone structure)

1. **Introduction:** motivation, RQ1–RQ3, a summary of findings.
2. **Related work:** as in the milestone, plus self-consistency / majority voting (used as the compute baseline).
3. **Task and data (new):**
   - an example patient: evidence codes next to the rendered text;
   - the 49 labels and their 3-level hierarchy;
   - the dev and held-out splits;
   - the KG: structure plus an excerpt of the original vs the repaired KG.
4. **Method:**
   - 4.1 Reference systems, with a pipeline figure.
   - 4.2 Reproducing MedRAG fairly (Part 1): the four bugs, with the failure-type table as evidence.
   - 4.3 Error-source analysis with oracle evidence (Step A).
   - 4.4 Improving evidence selection (Step B) and use (Step C), each motivated by a measured failure.
5. **Experimental setup:**
   - metrics: L1–L3, strict + normalised as the main score, raw MedRAG score for comparability, prediction rate, Recall@K, KG hit@K, calls and tokens;
   - the compute-matched baseline;
   - McNemar test.
6. **Results:** RQ1 table → RQ2 oracle table → RQ3 table with cost columns → held-out table.
7. **Analysis:** failure breakdown before and after, worked examples, per-disease accuracy.
8. **Limitations and conclusion.**
9. **Appendix:** full prompts (original and fixed), KG repair details.
