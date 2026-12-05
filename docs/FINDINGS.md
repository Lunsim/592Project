# Part 1 results: fixed MedRAG and baselines (dev split, n = 551)

Fixed prompt, patient text sent once, 49 labels. Runs are in `results/dev/{llm,rag,medrag}_fixed/`; the table is `results/dev/summary.csv`.

| System | L1 | L2 | L3 | Answers needing the normaliser | Input tokens/case | Output tokens/case (of which reasoning) | vs MedRAG: only this right / only MedRAG right, p |
|---|---|---|---|---|---|---|---|
| LLM-only | 90.20 | 89.11 | 74.23 | 0 | 1,096 | 960 (444) | 17 / 69, p < 0.001 |
| Naive RAG | 94.01 | 93.65 | 82.21 | 2 | 1,383 | 931 (403) | 17 / 25, p = 0.28 |
| MedRAG | **94.92** | **94.56** | **83.67** | 0 | 1,657 | 844 (356) | (reference) |

- **The prompt fix works.** 1,651 of 1,653 answers are directly scorable, up from about 90% in the milestone. Raw and normalised scores are now essentially the same.
- **RQ1: retrieved cases add +8.0 points at L3** (Naive RAG vs LLM-only: 60 vs 16 cases, p < 0.001).
- **RQ1: the KG adds +1.5 points, not significant** (MedRAG vs Naive RAG, p = 0.28).
- **All systems improved over the milestone,** by 3–6 points at L3 (milestone normalised scores: 71.7 / 78.0 / 77.1). The prompt and input fixes help every system.
- **Hidden reasoning tokens are about 40% of output.** They are counted in the output tokens above.

**Where the KG helps, now that the prompt is fixed.** Same patients, MedRAG vs Naive RAG:

| Retrieved case | KG hint | n | MedRAG wrong | Naive RAG wrong |
|---|---|---|---|---|
| right | right | 173 | 7 | 10 |
| right | wrong | 236 | 41 | 36 |
| right | empty | 38 | 0 | 0 |
| wrong | right | 34 | **6** | **14** |
| wrong | wrong / empty | 70 | 36 | 38 |

- **With the fixed prompt, a correct hint is used.** When the retrieved case is wrong but the KG is right, MedRAG fixes 8 of the 14 errors Naive RAG makes. With the milestone prompt it fixed only 1 of 16.
- **The bottleneck has moved to KG retrieval.** The hint is right only 37.6% of the time, and a wrong hint costs about 5 errors.
- **So the ignored-hint problem in section 3 was partly a prompt artefact.** Step A will test this properly.

# Step A results: where do errors come from? (dev split, n = 551)

Both runs are MedRAG with the fixed prompt; each changes one piece of evidence to the true disease's.

| Run | Evidence | L1 | L2 | L3 | vs MedRAG (only this right / only MedRAG right), p |
|---|---|---|---|---|---|
| MedRAG | retrieved case + retrieved KG hint | 94.92 | 94.56 | 83.67 | (reference) |
| A1 Oracle case | most similar training case **of the true disease** + retrieved KG hint | 96.01 | 95.83 | **88.38** | 26 / 0, p < 0.001 |
| A2 Oracle KG | retrieved case + KG facts **of the true disease** (original KG) | 95.83 | 95.46 | **88.02** | 31 / 7, p < 0.001 |

- **Answer to RQ2: both kinds of retrieval are real bottlenecks.**
  - Perfect case retrieval adds +4.7 points.
  - Perfect KG retrieval adds +4.4 points, even with the original, mostly pain-value KG content.
  - So the model *does* use correct evidence.
- **About 12% of errors remain even with perfect evidence.** These are reasoning errors, or cases the evidence cannot separate.
  - Of the 16.3 points MedRAG is missing, about 4.5 are recoverable by each kind of retrieval and the rest is reasoning.
- **Caveat:** oracle evidence names the true disease. The oracles measure "if retrieval had pointed to the right disease"; they are not systems.
- **Cost:** no extra cost (one call; about the same tokens).
- **Oracle-case fallback:** there are 2 Ebola patients, and the dev retrieval pool has no Ebola case. Both keep the retrieved case.

# Step B, part 1: choosing the KG retriever (embeddings only, no LLM calls)

How often each retriever's top KG disease is the true disease (`results/dev/kg_retrieval_hits.csv`):

| KG | Retriever | hit@1 | hit@3 | Empty |
|---|---|---|---|---|
| original | MedRAG (whole case vs 5 facts, threshold 0.5, count matches) | 37.6 | 60.4 | 39 |
| repaired | whole case vs each fact, disease = best fact | 47.2 | 69.9 | 0 |
| repaired | **whole case vs each fact, disease = mean over its facts ("profile")** | **55.2** | **76.2** | 0 |
| repaired | symptom-level: each finding votes for the diseases of its 3 nearest facts | 32.8 | 58.4 | 0 |
| repaired | symptom-level, centred by specificity | 34.5 | 57.9 | 0 |

- **Repaired KG + profile retriever:** +17.6 points hit@1, +15.8 hit@3, and no empty hints. This is the chosen setting.
- **Symptom-level matching does worse, despite the milestone proposal.** Most findings are generic pain questions (location, intensity, onset), which match every disease. Specificity weighting did not fix this. This is a useful negative result for the report.
- **Note:** the retriever was chosen on the dev split; the held-out split (Step D) checks it.

# Steps B and C results: better KG retrieval, and presenting the KG as a differential (dev split)

| Run | Change | L3 | Input / output tokens | vs MedRAG (only this right / only MedRAG right), p | vs Naive RAG, p |
|---|---|---|---|---|---|
| Naive RAG | no KG | 82.21 | 1,383 / 931 | 17 / 25, p = 0.28 | (reference) |
| MedRAG | original KG, MedRAG retriever | **83.67** | 1,657 / 844 | (reference) | 25 / 17, p = 0.28 |
| B1 | repaired KG + profile retriever (KG hit@1 37.6 → 55.2%) | 82.94 | 1,561 / 853 | 12 / 16, p = 0.57 | 22 / 18, p = 0.64 |
| C1 | B1 + top-3 KG candidates + "compare each" instruction | 81.85 | 1,740 / 930 | 14 / 24, p = 0.14 | 19 / 21, p = 0.87 |

- **Better KG retrieval did not improve diagnosis,** although the hint is right far more often (207 → 304 patients).
- **Why: the KG retriever and the case retriever succeed on the same patients.**
  - Among the 104 patients whose retrieved case is wrong, the KG hint is right for **34 with either KG**.
  - All 97 extra correct hints of the repaired KG went to patients whose retrieved case was already right. There the hint is redundant: B1 gets 28 wrong vs Naive RAG's 26.
  - Both retrievers embed the same case text, so they fail together.
  - The KG helps only where it is complementary: when the case is wrong and the KG is right, B1 gets 9 wrong vs Naive RAG's 21.
- **The top-3 differential made things slightly worse** (−1.1 vs B1, not significant).
  - Extra candidates distract more than they help: when the case is right and only KG@3 is right, C1 gets 14 wrong vs Naive RAG's 10.
  - It also costs about 180 more input and about 80 more output tokens per patient.
- **Consequence for the research question:**
  - For KG-enhanced retrieval to help, the KG evidence must be **complementary** to case retrieval: right on the patients where case retrieval fails.
  - Making it more accurate on average is not enough.
  - This is the main lesson of Part 2.

# Step C2 result: top-3 retrieved cases + "compare" instruction (dev split)

This is Naive RAG with the 3 most similar past patients instead of 1, plus an instruction to compare the new patient with each one rather than follow the majority. There is no KG.

| Run | L1 | L2 | L3 | Input / output tokens | vs Naive RAG | vs MedRAG |
|---|---|---|---|---|---|---|
| Naive RAG (1 case) | 94.01 | 93.65 | 82.21 | 1,383 / 931 | (reference) | 17 / 25, p = 0.28 |
| MedRAG (1 case + KG) | 94.92 | 94.56 | 83.67 | 1,657 / 844 | 25 / 17, p = 0.28 | (reference) |
| **C2 (3 cases + compare)** | **96.19** | **96.19** | **84.57** | 1,984 / 954 | 29 / 16, p = 0.07 | 24 / 19, p = 0.54 |

- **Best system without oracle evidence.** It is the highest at all three levels: +2.4 L3 over Naive RAG (borderline, p = 0.07) and +0.9 over MedRAG (not significant).
- **It recovers the patients it was designed for.**
  - Among the 33 patients whose true disease is the 2nd or 3rd retrieved case, C2 gets 6 wrong vs Naive RAG's 19, recovering 13 of them.
  - When the top-1 case is right, it does not get distracted: 42 wrong vs 46.
  - When none of the 3 cases is right, it is slightly worse: 37 vs 33.
- **It does what a plain vote cannot.** A majority vote over the same 3 cases is right only 80.9% of the time; the comparison instruction is what makes it work.
- **Cost:** one LLM call, about 600 more input tokens than Naive RAG and about 330 more than MedRAG.
- **Contrast with the KG.** More *cases* help where more *KG candidates* (C1) did not. Retrieved cases are concrete patients the model can compare finding by finding, whereas the KG facts are short and generic.

# Milestone failure analysis (before the fixes), and what to do about it

Dev split (`data/final_split`), 551 test cases. Model: gpt-6-luna.
All numbers come from saved outputs; no new API calls were made.
Reproduce with `python3 src/analysis.py all`; outputs are written to `results/milestone/analysis/`.

## Summary

| Error source | Size | Type of problem | How we handle it |
|---|---|---|---|
| 1. Answer formatting | 8–11% of answers are unscorable | Measurement | Fix in evaluation (normaliser). E3 asks whether a constrained output adds anything beyond that. |
| 2. Missing label (*Localized edema*) | 16 cases (2.9%) | Benchmark setup bug | Fix in prompt and metric for all systems. |
| 3a. KG hint is wrong | 63% of hints wrong, 40 empty | Knowledge **retrieval** | E1: better KG retrieval |
| 3b. A correct KG hint is ignored | correct hint rescues 1 of 35 extra cases | Knowledge **use** (reasoning) | E1: top-3 differential; E2: comparison instruction |
| 4. Case retrieval | Recall@1 81% → Recall@10 93% | Case retrieval | E2: more cases |

The story for the report: **decompose the errors first, fix the measurement and setup problems, then target retrieval and reasoning separately.**

---

## 1. Answer formatting: a measurement error, not a diagnosis error

### What happens

MedRAG's evaluation:
1. finds the line `**Diagnosis**: ...` with the regex `\*\*Diagnosis\*\*:\s*(.*?)(?:\.|\n|$)`;
2. keeps the text up to the first period or newline;
3. splits it on `", "`; every part must be one of the permitted labels.

Anything else maps to "unknown" and is wrong at **all three levels**, even the coarse category levels.

| What the model wrote | True disease | Scored as |
|---|---|---|
| `Atrial fibrillation (suspected; not confirmed)` | atrial fibrillation | wrong |
| `Viral pharyngitis; urti` | viral pharyngitis | wrong |
| `Possible NSTEMI/STEMI` | possible NSTEMI / STEMI | wrong (the label is spelled `possible nstemi stemi`) |
| `### Diagnoses` `1. **Pericarditis**` `2. **Myocarditis**` | pericarditis | empty: there is no `**Diagnosis**:` line |

### How often (`A1_output_types.csv`)

"k (j)" means k answers of that type, j of which are correct after normalising.

| Type | LLM-only | Naive RAG | MedRAG |
|---|---|---|---|
| valid | 490 | 498 | 505 |
| parse miss | 5 (4) | 5 (4) | 9 (6) |
| multiple labels | 31 (12) | 25 (11) | 10 (3) |
| hedged ("X (suspected)") | 17 (11) | 11 (9) | 16 (14) |
| synonym / spelling | 2 (1) | 3 (2) | 1 (0) |
| refusal | 6 (0) | 9 (0) | 10 (0) |
| **not scorable** | **61** | **53** | **46** |

### Why the outputs are messy

All three systems use the same MedRAG prompt, so this is a property of that prompt rather than of MedRAG's retrieval. Five causes, from the prompt and the metric:

1. **The prompt contradicts itself about the field name.**
   - The output template says `1. **Diagnosis**: Answer.`.
   - Instruction 6 calls the same field `"Diagnoses (related to pain)"`.
   - Some answers follow instruction 6 and write `**Diagnoses (related to pain)**: GERD`, which the regex cannot find.
   - This explains 6 of the 19 parse misses. The other 13 are numbered lists under `### Diagnoses`.
2. **Nothing says "exactly one diagnosis".**
   - The section is titled `### Diagnoses` (plural), and the model is asked to produce a full clinical report.
   - So when two diseases are plausible, it often lists both (`a; b`).
3. **The permitted labels are not natural disease names.**
   - The list uses MedRAG's cleaned strings: `possible nstemi stemi`, `urti`, and the misspelt `larygospasm`.
   - The model often writes the normal name instead (`Possible NSTEMI/STEMI`, `Laryngospasm`), which then fails the exact match.
4. **The model hedges, as medical models are trained to.**
   - The prompt asks for a diagnosis from symptoms alone, with no tests.
   - A safety-tuned model naturally adds "(suspected; requires ECG confirmation)".
   - Clinically this is reasonable. The metric treats it as wrong.
5. **The metric is inconsistent about multiple labels.**
   - It splits only on `", "`.
   - So `a, b, c` gets credit if *any* label is correct (lenient), while `a; b` gets none (strict).
   - Scores therefore depend on which separator the model happened to use.

The prompt also comes from MedRAG's chronic-pain dataset (CPDD): it asks for physiotherapy, psychology and pain-medicine treatment plans. That is why answers are long (about 530 output tokens), even though only one line is scored.

### Why it matters for our research

- Up to 11% of answers are scored wrong for formatting reasons, and the effect is **unequal**: 61 for LLM-only, 46 for MedRAG.
- MedRAG's +0.4-point lead over Naive RAG in the milestone was smaller than this noise.
- If we kept the raw metric, an "improvement" could just mean the model formatted its answer better.

After normalising (L3, strict; `C1a_normaliser.csv`):

| System | Raw | Normalised | Prediction rate, raw → normalised |
|---|---|---|---|
| LLM-only | 66.79 | 71.69 | 89.1 → 98.9 |
| Naive RAG | 73.32 | **78.04** | 90.6 → 98.4 |
| MedRAG | 72.96 | 77.13 | 91.7 → 98.2 |

Paired McNemar tests on these normalised answers:
- **MedRAG vs Naive RAG:** 11 cases right only for MedRAG, 16 right only for Naive RAG, p = 0.44, so no significant difference.
- **Both retrieval systems vs LLM-only:** p < 0.001.

### How we handle it

- **Treat it as an evaluation fix, not a contribution.**
  - Main results use normalised scoring (`src/parse.normalise`).
  - Raw MedRAG scoring is also reported, so our numbers stay comparable with the paper.
- **The normaliser's rules, stated in the report:**
  - remove qualifiers such as "(suspected)";
  - map known spellings to their label (e.g. "Laryngospasm" → `larygospasm`);
  - read the `### Diagnoses` section when the regex misses;
  - if several diseases are listed, take **the first one** (the model's top choice);
  - leave a refusal unscored.
- **E3 is narrowed.** The normaliser already recovers most of the gap, so E3 can no longer claim accuracy gains from parsing. Its remaining questions:
  - Does forcing **one label at generation time** fix what the normaliser cannot? Only 3 of 10 multi-label MedRAG answers are right after taking the first label.
  - Does a short output cut cost? It would drop roughly 530 output tokens to about 30.
- **This is the measurement the reviewer asked for under E3.** It goes in the report as the motivation for E3.

---

## 2. The missing label: *Localized edema*

### What happens

- DDXPlus has **49** pathologies (`data/ddxplus/release_conditions.json`). MedRAG covers *Localized edema* only partly:

  | Place | Contains *Localized edema*? |
  |---|---|
  | MedRAG's DDXPlus knowledge graph | **yes**: `localized_edema` has 49 facts |
  | KG category (`is_a` edge) | **no**: the disease has no category |
  | Label list in MedRAG's prompt | **no**: 48 labels |
  | MedRAG's metric dictionary (`metrics DDXPlus.py`) | **no**: no L1/L2 category |
  | Teammate's processed CSV (`Level 1` / `Level 2`) | placeholder only: Level 1 = "DDXPlus", Level 2 = "Localized edema" |

- **For the 16 Localized edema patients:**
  - The model is told to choose only from a list that excludes the true answer.
  - It answers "No diagnosis from the permitted list is established…", which is the correct behaviour given the instructions.
  - **24 of the 25 refusals** across the three systems are these cases.
- **Even a correct answer could not score:**
  - the metric maps an unknown label to the category "unknown";
  - the raw metric then lets "unknown" match "unknown", which is the quirk our strict protocol fixes.

### Why it is missing

**The MedRAG paper does not mention excluding it.**
- The paper says "DDXPlus contains 49 different diagnoses" (Sec. 5.1) and never mentions 48.
- Its dataset size implies all 49 diseases were used: 13,230 patients = 49 × 270 (30 test + 240 retrieval per disease).
- It gives no inclusion or exclusion criteria.
- So the gap exists only in the released code (the prompt list and the metric), not in the paper's described setup.

It is most likely an upstream oversight.
- MedRAG builds its label list and metric from its own category hierarchy, and *Localized edema* was never given a category in that hierarchy. Note that its KG has no `is_a` edge for it.
- So it dropped out of the prompt list and the metric, even though its symptom facts are in the KG.
- (*Acute pulmonary edema* also has a placeholder category in the CSV, but it did make it into the hierarchy, under respiratory.)

### Why it matters

- **It inflated the milestone numbers.**
  - Under MedRAG's protocol, an answer that maps to no label (e.g. a refusal) becomes "unknown", and the true label *Localized edema* is also "unknown". The script then counts them as a match.
  - So refusals on Localized edema patients were scored **correct**: 7 for LLM-only, 9 for Naive RAG and 10 for MedRAG.
  - That inflates milestone Level 3 accuracy by about 1.3–1.8 points, slightly in MedRAG's favour.
  - Our strict protocol already removed this. Adding the label removes it everywhere.
- Every system loses these 16 cases, so accuracy is capped at about 97%. The ranking between systems does not change.
- It inflates the "refusal" count. Left uncorrected, it would wrongly suggest the model refuses too often and that an output constraint (E3) should fix it.

### How we handle it

- **Fix it in the setup, for all systems:**
  - add `localized edema` to the prompt's label list;
  - add it to the metric hierarchy, with a category we choose and state in the report.
- **Report it in the Method as a "setup correction"**, next to the path-embedding bug. It is not an extension.
- **Cost:** one re-run of the three reference systems. Experiment D re-runs two of them anyway.

---

## 3. The KG hint: our main research question

### How MedRAG's KG hint works (label-free adaptation)

1. Embed the whole patient case as one vector.
2. Find the 5 most similar KG symptom nodes (cosine > 0.5).
3. Pick the disease with the most matched facts.
4. Paste that one disease's facts into the prompt.

### Problem A: the hint is usually wrong (`A3_kg_hint_distribution.csv`)

- **Correct only 37.4% of the time,** and empty for 40 patients.
- **Only 38 of the 49 diseases are ever suggested.**
- **The KG retriever is biased toward a few diseases:**

  | Suggested disease | Times suggested | True cases | Precision |
  |---|---|---|---|
  | acute laryngitis | 90 | 14 | 14% |
  | viral pharyngitis | 39 | 30 | 18% |
  | acute rhinosinusitis | 29 | 8 | 24% |
  | acute pulmonary edema | 21 | 8 | 5% |

- **Why:**
  - A single vector for 20+ findings matches generic nodes like cough, fever and sore throat.
  - Counting matched facts then favours diseases with many generic facts.

### Problem B: the model barely uses the hint

Naive RAG gives the model the **same retrieved case** but no KG hint. So comparing the two on the same patients isolates the effect of the hint.

| Retrieved case | KG hint | n | MedRAG wrong | Naive RAG wrong (no KG) |
|---|---|---|---|---|
| right | right | 171 | 12 | 18 |
| right | wrong | 237 | 57 | 51 |
| right | empty | 39 | 0 | 0 |
| wrong | right | 35 | **15** | **16** |
| wrong | wrong / empty | 69 | 42 | 36 |

Counts use exact label match after normalising.

- **A wrong hint does little harm.** It adds about 6 errors (57 vs 51). Most of the 57 errors happen on cases that are hard anyway.
- **A correct hint does little good.** When the retrieved case is wrong but the KG is right, MedRAG still fails 15 of 35, about the same as without any hint (16).
- **The net effect is about zero,** which is why MedRAG ≈ Naive RAG.

My earlier claim that a wrong KG hint "triples the error rate" was wrong. That comparison was within MedRAG only, and showed correlation, not cause.

### Why this is the core of the project

It answers our research question, whether errors come from retrieval or from reasoning, directly. MedRAG's KG fails at **both** steps:
- **Retrieval:** the right knowledge is rarely found (37%).
- **Reasoning:** when the right knowledge is found, the model does not use it.

### How we handle it: E1, in three steps

1. **Upper bound: give the model the correct disease's KG facts (1 run, the "oracle KG").**
   - This tests whether *perfect* KG retrieval would help at all.
   - If accuracy barely moves, improving the KG retriever is pointless, and the problem is how the hint is used.
   - It is the cleanest single test of "retrieval or reasoning".
2. **Retrieval fix (embedding calls only, then 1–2 runs):**
   - match each symptom separately, instead of the whole case as one vector;
   - down-weight hub diseases (diseases with many generic facts);
   - use the repaired KG.
   - Measure the hint's hit rate (top-1, top-3) **before** any LLM run.
3. **Usage fix (1–2 runs): give the top-3 candidate diseases plus the facts that tell them apart,** instead of one disease that may be wrong.
   - This targets Problem B.
   - It turns the hint into a differential diagnosis the model must check against the retrieved case.
   - It links E1 with E2's comparison instruction.

**What counts as success:**
- MedRAG+E1 beats Naive RAG significantly, and the "case wrong, KG right" group shows real rescues.
- If even the oracle KG does not help, that is a valid negative result: on DDXPlus, the retrieved case already carries the information the KG would add.

---

## 4. Case retrieval (for completeness)

`results/retrieval_recall.csv`:

| K | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| Recall@K: the true disease appears among the K retrieved cases | 81.1 | 87.1 | 89.3 | 92.9 |
| Accuracy of a majority vote over the K cases | 81.1 | 80.9 | 80.4 | 80.2 |

- The right case is often within the top 3–10, so retrieving more cases can help (E2).
- Simply voting over the retrieved cases does not help. The LLM has to *compare* them against the patient (E2's comparison instruction).

---

## 5. What is wrong with MedRAG's original DDXPlus KG

The file is `knowledge graph of DDXPlus.xlsx` (1,737 triples), released by MedRAG. It is really **three pieces glued together**, and they don't agree with each other.

| Piece | Rows | Diseases covered | Content |
|---|---|---|---|
| (a) Hand-written summaries | 0–213 | **48** (exactly MedRAG's label list) | 3–9 short facts per disease, e.g. pneumonia → "Fever, productive cough, and pleuritic chest pain" |
| (b) Category tree (`is_a`) | 214–244 | **22** diseases → 9 categories → 3 top nodes | e.g. pneumonia is *not* linked |
| (c) DDXPlus question–answer facts | 245–1736 | **49** (taken straight from the data) | e.g. "How intense is the pain?: 6", "Do you feel pain somewhere?: sole(L)" |

### Problems

1. **Piece (c) is almost entirely about pain, not about the disease.**
   - It uses only 29 of the 223 DDXPlus questions.
   - 88% of its facts are about pain (location, intensity, onset speed, character), and 48% are just a 0–10 score.
   - Each disease lists *every value seen*: localized edema has "How intense is the pain?" = 2, 3, 4, 5, 6, 7 and 8. These are values copied from individual patients, not disease knowledge.
   - The likely reason: MedRAG was designed for a chronic-pain dataset, so its DDXPlus adaptation kept only the pain-related questions.
   - Defining findings are missing: localized edema's 49 facts never mention **swelling**.
2. **Most facts don't tell diseases apart.**
   - 68 of the 180 distinct question–answer facts appear under 5 or more diseases. "Traveled out of the country: N" appears under 48 diseases.
   - Our KG retriever matches the case against these facts and counts matches. Diseases with many generic pain facts therefore win.
   - That is the hub bias in section 3: *acute laryngitis* is suggested 90 times, with 14% precision.
3. **Inconsistent node names split the same disease into two nodes.** There are 54 disease nodes for 49 diseases:
   - `boerhaave` (43 facts) and `boerhaave_syndrome` (3 facts);
   - `possible_nstemi__stemi` and `possible_nstemi_stemi`;
   - `acute_copd_exacerbation__infection` and `acute_copd_exacerbation_infection`;
   - `bronchospasm__acute_asthma_exacerbation` and `bronchospasm_acute_asthma_exacerbation`;
   - `guillainbarré_syndrome` and `guillain_barre_syndrome`.

   Facts and category links are attached to different spellings of the same disease.
4. **The category tree is incomplete and does not match the metric.**
   - Only 22 of 49 diseases have a category in the KG.
   - The metric's hierarchy (`metrics DDXPlus.py`) gives categories to 48 diseases, using different top levels ("Organ Systems" / "Disorders" instead of "internal_medicine" / "psychiatry" / "surgery").
   - So the hierarchy that MedRAG's L1/L2 scores rely on is not the one in the released KG.

### Why *Localized edema* is missing

- **What the files show:** pieces (a) and (b), the prompt's label list and the metric all use the **same 48-disease list**. Only piece (c), copied directly from DDXPlus, has all 49.
  - So localized edema was dropped when MedRAG built its curated disease list, and everything built from that list inherited the gap.
  - Localized edema appears only in the raw pain facts, and only under a non-standard name (like the other duplicate nodes).
- **What the paper says:** "49 different diagnoses", with no exclusion.
- **Hypothesis, unverified:** the paper builds its disease list by clustering disease names and keeping "the most common disease name within each cluster". Clustering *localized edema* with *acute pulmonary edema* (both "… edema") would silently drop one of them. This fits the evidence, but we cannot confirm it.

### What this means for E1 ("repaired KG")

The milestone's "KG repair" becomes concrete:

1. **Merge duplicate nodes** (54 → 49 diseases).
2. **Complete the category tree** for all 49 diseases, using the metric's hierarchy so the KG and the evaluation agree. This adds localized edema.
3. **Replace the per-patient pain values with disease-level facts** from DDXPlus's `release_conditions.json`. That file lists each disease's symptoms and antecedents (median 17 per disease); for localized edema it includes "Where is the swelling located?".
4. **Weight facts by specificity,** so that facts shared by many diseases count less.

**Caveat for the report:** `release_conditions.json` is the specification DDXPlus used to *generate* the patients. A KG built from it is an idealised textbook. That is still fair: it is disease-level knowledge and contains no patient labels. But the report should say so, and present the original KG as the realistic setting and the repaired KG as close to the best case.

## Prompt fix (`src/prompts.py`, `system_prompt(mode, fixed=True)`)

The original prompts are still available: `fixed=False` reproduces the milestone prompts exactly, and I checked this programmatically. The fixed version changes only the diagnosis instructions. The tasks, the report sections and the KG instructions stay the same.

| Problem (section 1) | Fix in the prompt |
|---|---|
| P1: field called both "Diagnosis" and "Diagnoses (related to pain)" | The field is called "Diagnosis" everywhere (instructions 6 and 7, and the template). |
| P2: nothing asks for exactly one diagnosis | "The Diagnosis field must contain EXACTLY ONE label… Choose the single most likely diagnosis. Do not list several labels, and do not use ';' or ','." The template slot now reads `<exactly one label from the list>`. |
| P3: labels are not natural names | "Copied character-for-character from this list", with the awkward cases spelled out: `possible nstemi stemi` (not NSTEMI/STEMI), `urti`, `larygospasm`, `guillain barre syndrome`, `hiv initial infection`. |
| P4: hedging on the Diagnosis line | "Do not add qualifiers such as suspected, possible, provisional… Put uncertainty, differentials and tests in Explanations of diagnose. Always give one label, never 'none'." |
| P5: missing label | `localized edema` is added to the list (49 labels). |
| Metric separator (`, ` vs `; `) | A prompt cannot fix this. P2 makes multiple labels rare, and normalised scoring always scores only the first label. |

- **The normaliser stays as a safety net.** Each run reports raw score, normalised score and the share of answers still needing normalisation.
- **The fixed prompt becomes the new reference prompt.** It is used for LLM-only, Naive RAG and MedRAG, and for every extension built on them.
- **Report framing:** the fix is a setup correction, so the reference systems are re-run once with it.

## Open decisions

1. **Add *Localized edema* to the label list and the metric for all new runs?** (Recommended.)
   - Which category should it get? Options: `cardiovascular_system`, or a separate "other" group.
2. **Add the oracle-KG run to C2, ahead of the KG-retriever variants?** (Recommended.)

## Step D2 result: held-out balanced split (343 = 49 diseases x 7, never tuned on)

| Run | L1 | L2 | L3 | prompt tok/case |
|---|---|---|---|---|
| LLM-only | 94.46 | 92.71 | 78.13 | 1,080 |
| Naive RAG | 95.63 | 95.63 | 86.59 | 1,355 |
| MedRAG | 96.50 | 96.21 | 85.13 | 1,625 |
| C2 (3 cases + compare) | 95.92 | 95.92 | 87.17 | 1,929 |

Paired exact McNemar at L3 (only-first-right / only-second-right): RAG vs LLM 38/9 p<0.001; MedRAG vs LLM 35/11
p=0.0005; MedRAG vs RAG 6/11 p=0.33; C2 vs RAG 8/6 p=0.79; C2 vs MedRAG 14/7 p=0.19.
All 1,372 answers valid (prompt fix holds). Case retrieval: Recall@1 82.2, Recall@3 86.0.

Errors by where the right case was ranked (C2 / RAG / MedRAG wrong):
top-1 right (282): 15 / 17 / 25; rank 2-3 (13): 3 / 4 / 3; none in top 3 (48): 26 / 25 / 23.

Reading: retrieval helps a lot (+8.5 L3 over LLM-only) and replicates. The KG adds nothing over Naive RAG
(-1.5, n.s.), as on dev. C2's dev gain does not replicate clearly: only 13 held-out patients have the
right case at rank 2-3 (vs 33 on dev), so the mechanism C2 targets has almost nothing to fix here.

## Retrieval headroom check (no API calls)

Recall@K of the true disease among retrieved training cases. Lexical retrievers work on `Case Text` of the
training records only, with no labels and no definitions file. Test/train overlap check: no duplicate texts;
5/551 (dev) and 6/343 (balanced) test patients have a finding set identical to some training patient.

| Retriever | dev R@1 | dev R@3 | balanced R@1 | balanced R@3 | distinct-diagnosis R@5 (dev / bal) |
|---|---|---|---|---|---|
| dense, json.dumps(record) (MedRAG, current) | 81.1 | 87.1 | 82.2 | 86.0 | 96.9 / 98.3 |
| TF-IDF (1-2 grams) on Case Text | 96.6 | 99.1 | 99.1 | 99.7 | 99.6 / 100 |
| Jaccard over finding sets | 96.0 | 98.0 | 97.7 | 99.4 | 99.6 / 100 |
| RRF dense + TF-IDF + Jaccard | 93.1 | 97.3 | 95.9 | 99.4 | 99.6 / 100 |

Reading: the "no correct case in top 3" group (about two-thirds of every system's errors) is a failure of
the dense retriever, not an inherent limit. DDXPlus case texts are built from a fixed question set, so shared
findings are shared strings, which lexical matching captures and the embedding of the full record dilutes.
Caveat for the report: a TF-IDF 1-NN label alone would score about 96.6 L3 on dev, so any LLM system must be
compared against this no-LLM baseline.

## Step R: better case retrieval and use (R0-R3) + compute control (D1)

Motivation: on both splits about two-thirds of every system's errors are patients whose correct case is not
in the top 3 retrieved (Step D2). The retrieval headroom check above shows this is a failure of MedRAG's dense
retriever. Step R tests the proposal's reranking/hybrid-retrieval idea and two ways of using the candidates.

### Experiments (each changes one thing against a named baseline)

| ID | Run folder | Change | Baseline |
|---|---|---|---|
| R0 | `results/<split>/R0_knn_baseline.csv` | no LLM: label of the nearest training case | — |
| R1a | `rag_fixed_ret-tfidf` | Naive RAG, case retriever dense -> TF-IDF on Case Text | Naive RAG |
| R1 | `rag_fixed_ret-tfidf_cases3_use-compare` | C2 (3 cases + compare), retriever dense -> TF-IDF | C2 |
| R2 | `rag_fixed_ret-tfidf_sel-distinct_cases5_use-compare` | best case for each of 5 distinct diagnoses (instead of 3 nearest) | R1 |
| R3 | `medrag_fixed_ret-tfidf_sel-distinct_cases5_use-compare_kg-repaired_kgev-candidates` | R2 + repaired-KG facts for those 5 candidate diseases | R2 |
| D1 | `medrag_fixed_n5` | MedRAG, 5 answers per patient, majority vote at 1/3/5 | MedRAG |

TF-IDF (1-2 grams, sublinear tf) was chosen over Jaccard and RRF by dev Recall@1 only, then confirmed on held-out.

### Results, dev (n=551), L3 strict, McNemar vs MedRAG (only-this-right / only-MedRAG-right)

| System | L1 | L2 | L3 | prompt tok | completion tok | vs MedRAG |
|---|---|---|---|---|---|---|
| R0 dense 1-NN (no LLM) | 94.19 | 93.28 | 81.13 | 0 | 0 | |
| **R0 TF-IDF 1-NN (no LLM)** | **100** | **100** | **96.55** | 0 | 0 | |
| MedRAG | 94.92 | 94.56 | 83.67 | 1,657 | 844 | — |
| D1 MedRAG vote@3 | 94.92 | 94.37 | 82.94 | 1,657 | 4,230 | 4/8, p=0.39 |
| D1 MedRAG vote@5 | 94.92 | 94.37 | 83.30 | 1,657 | 4,230 | 5/7, p=0.77 |
| C2 (dense) | 96.19 | 96.19 | 84.57 | 1,984 | 954 | 24/19, p=0.54 |
| R1a | 95.83 | 95.64 | 87.30 | 1,390 | 901 | 30/10, p=0.002 |
| **R1** | **97.64** | **97.64** | **89.47** | 2,004 | 922 | **40/8, p<0.001** |
| R2 | 95.64 | 95.64 | 87.11 | 2,482 | 972 | 29/10, p=0.003 |
| R3 | 96.37 | 96.37 | 87.11 | 2,976 | 896 | 30/11, p=0.004 |

### Results, held-out balanced (n=343)

| System | L1 | L2 | L3 | vs MedRAG |
|---|---|---|---|---|
| R0 TF-IDF 1-NN (no LLM) | 100 | 100 | 99.13 | |
| MedRAG | 96.50 | 96.21 | 85.13 | — |
| C2 (dense) | 95.92 | 95.92 | 87.17 | 14/7, p=0.19 |
| R1a | 98.25 | 97.96 | 90.67 | 24/5, p=0.0005 |
| **R1** | **99.13** | **99.13** | **93.88** | **31/1, p<0.001** |

### What it shows

1. **Reranked retrieval beats MedRAG clearly.** R1 is +5.8 L3 (dev) and +8.8 (held-out) over MedRAG, at one
   LLM call and no KG. The retriever swap alone (R1a) gives +3.6 / +5.5.
2. **Majority voting (D1) does not help:** 5x completion compute, L3 83.3 vs 83.7. The gain of R1 comes from
   better evidence, not more compute (reviewer's compute question).
3. **Distinct-diagnosis candidates (R2) are worse than the 3 nearest cases (R1):** -2.4. Showing 5 different
   diseases invites the model to switch away from the right top case.
4. **KG facts for the candidates (R3) add nothing over R2** (87.11 both), consistent with Steps B/C: the KG
   does not help the model tell apart the diseases that it confuses.
5. **The LLM is now the bottleneck (RQ2).** The TF-IDF top case is right for 532/551 dev patients; the LLM
   overrides it for 51-65 of them (R1: 51; held-out R1: 19 of 340). It overrides in consistent directions
   (R1a, dev): bronchitis -> acute COPD exacerbation (14), URTI -> influenza (13), chronic -> acute
   rhinosinusitis (9). It rescues 8-13 of the 19 wrong top cases. Every LLM system is below the no-LLM R0.
   A gate (nearest label when the top-3 TF-IDF cases agree, R1 otherwise; computed from saved outputs) gives
   96.01, still below R0: on the 36 disagreeing patients R0 is right for 22, R1 for 19.
6. **Caveat for the report:** DDXPlus is synthetic; its case texts are built from a fixed question set, so
   same-disease patients share literal sentences. R0's near-perfect score reflects that property, and would
   not carry over to real clinical notes. The comparison that matters for RQ3 is between LLM systems given
   the same backbone, where R1 is the best.

## Combining MedRAG's KG with RC-RAG

RC-RAG (TF-IDF top-3 cases + compare instruction) plus a KG hint placed after the cases, in MedRAG's wording.
Runs: `medrag_fixed_ret-tfidf_cases3_use-compare` (MedRAG's original KG and retriever) and `..._kg-repaired`
(repaired KG, profile retriever).

| System | dev L1 | dev L3 | held-out L1 | held-out L3 | prompt / completion tok (dev) | vs RC-RAG (dev) | vs RC-RAG (held-out) |
|---|---|---|---|---|---|---|---|
| RC-RAG | 97.64 | 89.47 | 99.13 | 93.88 | 2,004 / 922 | — | — |
| RC-RAG + MedRAG's KG | 98.00 | 90.93 | 99.13 | 92.71 | 2,278 / 857 | 16/8, p=0.15 | 4/8, p=0.39 |
| RC-RAG + repaired KG | 97.28 | 90.02 | — | — | 2,182 / 859 | 11/8, p=0.65 | — |

- Both beat MedRAG clearly (dev 43/3 and 43/8; held-out 29/3).
- The KG adds nothing significant on top of RC-RAG: +1.5 on dev, -1.2 on held-out. This is consistent with the
  complementarity finding: with TF-IDF retrieval the top case is already right for 532/551 patients, so a correct KG
  hint lands on a wrong top case for only 9 (original KG) or 8 (repaired) dev patients, and 3 held-out patients.

## Review fixes (no LLM calls)

- BM25 on case text (our numpy implementation, k1=1.5, b=0.75): R@1 / R@3 = 97.3 / 99.1 (natural), 99.7 / 100 (balanced).
  Same picture as TF-IDF; added post hoc as the standard lexical baseline.
- Errors split by whether the TOP retrieved case is right (comparable across 1- and 3-case systems), natural split:
  Naive RAG 46 right-top / 52 wrong-top; MedRAG 48/42; comparison only 42/43; lexical only 59/11; RC-RAG 51/7.
  Balanced: Naive RAG 17/29; MedRAG 25/26; comparison only 15/29; lexical only 30/2; RC-RAG 19/2.
- DDXPlus definitions (release_conditions.json, used for analysis only): bronchitis and acute COPD exacerbation both
  list COPD (E_123), smoking (E_79) and wheezing (E_214); only the exacerbation adds flare-ups (E_72) and severe COPD
  (E_31). COPD patients labelled bronchitis are distinguished only by the absence of two findings.

## RC-RAG with k=5 on the balanced split (final method, held-out check)

Run: `rag_fixed_ret-tfidf_cases5_use-compare` on `balanced` (343 calls).

| | L1 | L3 | vs MedRAG (85.13) | vs k=3 (93.88) |
|---|---|---|---|---|
| RC-RAG k=5 | 98.54 | 93.00 | 31/4, p<0.001 | 4/7, p=0.55 |

k=5 was chosen on the natural split (90.38 vs 89.47 for k=3, not significant). On the balanced split it is slightly
below k=3, also not significant: the choice of k barely matters; the gain over MedRAG holds (+7.9 points).
Errors: 24, of which 22 have a correct top retrieved case.

Dense case-text retrieval check (embeddings only, `results/retrieval_dense_casetext.csv`): Recall@1 rises from
81.1 (full record) to 92.4 (case text only) on natural, 82.2 → 93.6 on balanced; TF-IDF 96.6 / 99.1. Most of the
dense retriever's gap comes from embedding the whole record.

## RC-RAG k=5 + MedRAG's KG (ablation)

Runs: `medrag_fixed_ret-tfidf_cases5_use-compare` on dev (551) and balanced (343).

| | Natural L3 | Balanced L3 | Tokens | vs RC-RAG k=5 |
|---|---|---|---|---|
| RC-RAG k=5 | 90.38 | 93.00 | 3,477 | — |
| + MedRAG's KG | 90.56 | 93.29 | 3,681 | 11/10 p=1.0; 8/7 p=1.0 |

The KG hint changes the answer for about 4% of patients, in both directions: no gain with five lexical cases, as with three.
