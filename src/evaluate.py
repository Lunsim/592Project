"""L1/L2/L3 accuracy, same logic as MedRAG's `metrics/metrics DDXPlus.py`.

The category dict below is copied from MedRAG in the same order. Note that it has
duplicate keys (pulmonary embolism, pneumonia, spontaneous pneumothorax, inguinal
hernia, allergic sinusitis); as in the original, the LAST entry wins.

Two denominators are reported:
  medrag : like the original -> rows with an empty/NaN field are dropped (.dropna())
  strict : all test cases; unparsed answers count as wrong  (recommended for the report)

Usage:
  python3 src/evaluate.py results/llm_gpt-6-luna.csv results/rag_gpt-6-luna_top1.csv results/medrag_gpt-6-luna_top1.csv --out results/scores.csv
"""
import argparse
import ast
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OS, DIS = "Organ Systems", "Disorders"
_entries = [
    ("acute copd exacerbation infection", ("organ Systems", "respiratory_system", "acute_copd_exacerbation_infection")),
    ("bronchiectasis", (OS, "respiratory_system", "bronchiectasis")),
    ("bronchiolitis", (OS, "respiratory_system", "bronchiolitis")),
    ("bronchitis", (OS, "respiratory_system", "bronchitis")),
    ("bronchospasm acute asthma exacerbation", ("organ Systems", "respiratory_system", "bronchospasm_acute_asthma_exacerbation")),
    ("pulmonary embolism", (OS, "respiratory_system", "pulmonary_embolism")),
    ("pulmonary neoplasm", (OS, "respiratory_system", "pulmonary_neoplasm")),
    ("spontaneous pneumothorax", (OS, "respiratory_system", "spontaneous_pneumothorax")),
    ("urti", (OS, "respiratory_system", "urti")),
    ("viral pharyngitis", (OS, "respiratory_system", "viral_pharyngitis")),
    ("whooping cough", (OS, "respiratory_system", "whooping_cough")),
    ("acute laryngitis", (OS, "respiratory_system", "acute_laryngitis")),
    ("acute pulmonary edema", (OS, "respiratory_system", "acute_pulmonary_edema")),
    ("croup", (OS, "respiratory_system", "croup")),
    ("larygospasm", (OS, "respiratory_system", "larygospasm")),
    ("epiglottitis", (OS, "respiratory_system", "epiglottitis")),
    ("pneumonia", (OS, "respiratory_system", "pneumonia")),
    ("atrial fibrillation", (OS, "cardiovascular_system", "atrial_fibrillation")),
    ("myocarditis", (OS, "cardiovascular_system", "myocarditis")),
    ("pericarditis", (OS, "cardiovascular_system", "pericarditis")),
    ("psvt", (OS, "cardiovascular_system", "psvt")),
    ("possible nstemi stemi", (OS, "cardiovascular_system", "possible_nstemi_stemi")),
    ("stable angina", (OS, "cardiovascular_system", "stable_angina")),
    ("unstable angina", (OS, "cardiovascular_system", "unstable_angina")),
    ("pulmonary embolism", (OS, "cardiovascular_system", "pulmonary_embolism")),
    ("gerd", (OS, "gastrointestinal_system", "gerd")),
    ("boerhaave syndrome", (OS, "gastrointestinal_system", "boerhaave_syndrome")),
    ("pancreatic neoplasm", (OS, "gastrointestinal_system", "pancreatic_neoplasm")),
    ("scombroid food poisoning", (OS, "gastrointestinal_system", "scombroid_food_poisoning")),
    ("inguinal hernia", (OS, "gastrointestinal_system", "inguinal_hernia")),
    ("myasthenia gravis", (OS, "neurological_and_muscular_system", "myasthenia_gravis")),
    ("guillain barre syndrome", (OS, "neurological_and_muscular_system", "guillain_barre_syndrome")),
    ("cluster headache", (OS, "neurological_and_muscular_system", "cluster_headache")),
    ("acute dystonic reactions", (OS, "neurological_and_muscular_system", "acute_dystonic_reactions")),
    ("tuberculosis", (DIS, "infectious_diseases", "tuberculosis")),
    ("hiv initial infection", (DIS, "infectious_diseases", "hiv_initial_infection")),
    ("ebola", (DIS, "infectious_diseases", "ebola")),
    ("influenza", (DIS, "infectious_diseases", "influenza")),
    ("chagas", (DIS, "infectious_diseases", "chagas")),
    ("acute otitis media", (DIS, "infectious_diseases", "acute_otitis_media")),
    ("acute rhinosinusitis", (DIS, "infectious_diseases", "acute_rhinosinusitis")),
    ("allergic sinusitis", (DIS, "infectious_diseases", "allergic_sinusitis")),
    ("chronic rhinosinusitis", (DIS, "infectious_diseases", "chronic_rhinosinusitis")),
    ("pneumonia", (DIS, "infectious_diseases", "pneumonia")),
    ("sle", (DIS, "autoimmune_and_immunological_diseases", "sle")),
    ("sarcoidosis", (DIS, "autoimmune_and_immunological_diseases", "sarcoidosis")),
    ("anaphylaxis", (DIS, "autoimmune_and_immunological_diseases", "anaphylaxis")),
    ("allergic sinusitis", (DIS, "autoimmune_and_immunological_diseases", "allergic_sinusitis")),
    ("anemia", (DIS, "hematological_disorders", "anemia")),
    ("panic attack", ("Psychiatric and Psychological Conditions", "psychiatric_and_stress_related_disorders", "panic_attack")),
    ("spontaneous rib fracture", ("Trauma and Injury", "trauma_and_injury_related_conditions", "spontaneous_rib_fracture")),
    ("spontaneous pneumothorax", ("Trauma and Injury", "trauma_and_injury_related_conditions", "spontaneous_pneumothorax")),
    ("inguinal hernia", ("Trauma and Injury", "trauma_and_injury_related_conditions", "inguinal_hernia")),
]
DIAG2CAT = dict(_entries)  # last duplicate wins, as in the original (48 labels; used for the milestone numbers)
# Our setup correction: MedRAG's hierarchy omits Localized edema (see FINDINGS.md). Category agreed with the team.
DIAG2CAT_49 = {**DIAG2CAT, "localized edema": (OS, "cardiovascular_system", "localized_edema")}


def clean(name):
    return (name.replace("_", " ").replace(".", "").replace(" /", "").replace("é", "e")
            .replace("-", " ").strip().lower())


def levels(diags, table=None):
    table = DIAG2CAT if table is None else table
    cats = [table.get(d, ("unknown", "unknown", "unknown")) for d in diags]
    return [set(clean(c[k]) for c in cats) for k in range(3)]


def score(pred, true_list, fix_unknown=False, table=None):
    true = set(map(clean, true_list))
    p = set(map(clean, str(pred).replace('"', "").split(", ")))
    tl, pl = levels(true, table), levels(p, table)
    if fix_unknown:  # original metric lets "unknown" match "unknown" (e.g. Localized edema vs unparsed answer)
        tl = [x - {"unknown"} for x in tl]
    return [int(bool(tl[k] & pl[k])) for k in range(3)]


def valid_rate(preds):
    """Disease prediction rate: share of answers that map to a valid label (all ', '-separated parts known)."""
    ok = [bool(str(x).strip()) and all(d in DIAG2CAT for d in map(clean, str(x).replace('"', "").split(", ")))
          for x in preds]
    return sum(ok) / len(ok)


def evaluate(result_csv, gt_csv):
    res = pd.read_csv(result_csv)[["Participant No.", "Generated Diagnosis"]]
    gt = pd.read_csv(gt_csv)
    m = res.merge(gt[["PATIENT_ID", "Filtered_Diagnoses"]], left_on="Participant No.",
                  right_on="PATIENT_ID", how="left")
    out = {}
    # strict: all cases, unparsed = wrong
    s = m.apply(lambda r: score(r["Generated Diagnosis"] if isinstance(r["Generated Diagnosis"], str) else "",
                                ast.literal_eval(r["Filtered_Diagnoses"]), fix_unknown=True), axis=1)
    out["strict"] = (len(m), [sum(x[k] for x in s) / len(m) for k in range(3)])
    # medrag: drop rows with NaN (original used df_result.dropna())
    md = m.dropna(subset=["Generated Diagnosis"])
    md = md[md["Generated Diagnosis"].str.strip() != ""]
    s2 = md.apply(lambda r: score(r["Generated Diagnosis"], ast.literal_eval(r["Filtered_Diagnoses"])), axis=1)
    out["medrag"] = (len(md), [sum(x[k] for x in s2) / max(len(md), 1) for k in range(3)])
    out["pred_rate"] = valid_rate(m["Generated Diagnosis"].fillna(""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--gt", default=os.path.join(ROOT, "data", "final_split", "ground_truth.csv"))
    ap.add_argument("--out", default=None, help="also save scores to this CSV")
    args = ap.parse_args()
    rows = []
    print(f"{'run':40s} {'denom':>8s} {'n':>5s} {'L1':>7s} {'L2':>7s} {'L3':>7s}")
    for path in args.results:
        res = evaluate(path, args.gt)
        pr = res.pop("pred_rate")
        for k, (n, (l1, l2, l3)) in res.items():
            print(f"{os.path.basename(path):40s} {k:>8s} {n:5d} {l1*100:7.2f} {l2*100:7.2f} {l3*100:7.2f}"
                  f"   pred_rate={pr*100:.2f}")
            rows.append({"run": os.path.basename(path), "denominator": k, "n": n,
                         "L1": round(l1 * 100, 2), "L2": round(l2 * 100, 2), "L3": round(l3 * 100, 2),
                         "pred_rate": round(pr * 100, 2)})
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- runs made by src/run.py
def score_run(run_dir, k_vote=1):
    """Scores one results/<split>/<run>/ folder (49-label table).

    raw        : MedRAG's regex output, MedRAG protocol (drop empty) and strict (all cases)
    normalised : src/parse.normalise output (one label), strict; with --samples, majority vote of the first k_vote
    cost       : mean LLM calls / prompt / completion tokens per patient (from API usage)
    """
    import collections
    import json
    recs = [json.loads(l) for l in open(os.path.join(run_dir, "predictions.jsonl"))]
    recs = list({r["id"]: r for r in recs}.values())
    from parse import normalise  # re-normalise at scoring time so every run uses the current rules
    for r in recs:
        r["norm"] = [normalise(d, t) for d, t in zip(r["raw"], r["reports"])]
    out, n = {"run": os.path.basename(run_dir), "n": len(recs)}, len(recs)

    def acc(rows, pred):
        s = [score(pred(r) or "", [r["true"]], fix_unknown=True, table=DIAG2CAT_49) for r in rows]
        return [round(100 * sum(x[k] for x in s) / max(len(rows), 1), 2) for k in range(3)]

    nonempty = [r for r in recs if r["raw"][0].strip()]
    out["raw_medrag_L1"], out["raw_medrag_L2"], out["raw_medrag_L3"] = acc(nonempty, lambda r: r["raw"][0])
    out["raw_strict_L3"] = acc(recs, lambda r: r["raw"][0])[2]

    def vote(r):
        c = collections.Counter(x for x in r["norm"][:k_vote] if x)
        return c.most_common(1)[0][0] if c else ""
    out["norm_L1"], out["norm_L2"], out["norm_L3"] = acc(recs, vote)
    out["pred_rate_raw"] = round(100 * sum(clean(r["raw"][0]) in DIAG2CAT_49 for r in recs) / n, 2)
    out["needs_normaliser"] = sum(clean(r["raw"][0]) not in DIAG2CAT_49 for r in recs)
    for f in ("calls", "prompt_tokens", "completion_tokens", "reasoning_tokens"):
        out[f"{f}/case"] = round(sum(r["usage"].get(f, 0) for r in recs) / n, 1)
    out["k_vote"] = k_vote
    return out, {r["id"]: int(vote(r) == r["true"]) for r in recs}


def mcnemar(a, b):
    """Exact McNemar p-value between two {id: correct} dicts (shared ids)."""
    from scipy.stats import binomtest
    ids = set(a) & set(b)
    x = sum(a[i] and not b[i] for i in ids)
    y = sum(b[i] and not a[i] for i in ids)
    return x, y, (binomtest(x, x + y).pvalue if x + y else 1.0)


def summarize(split, reference=None, votes=(1, 3, 5)):
    """One table per split: every run folder, plus McNemar vs the reference run."""
    base = os.path.join(ROOT, "results", split)
    rows, correct = [], {}
    for name in sorted(os.listdir(base)):
        d = os.path.join(base, name)
        if not os.path.exists(os.path.join(d, "predictions.jsonl")):
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        for k in (votes if cfg.get("samples", 1) > 1 else (1,)):
            if k > cfg.get("samples", 1):
                continue
            row, c = score_run(d, k)
            row["run"] = name + (f" (vote@{k})" if cfg.get("samples", 1) > 1 else "")
            rows.append(row)
            correct[row["run"]] = c
    if reference and reference in correct:
        for row in rows:
            x, y, p = mcnemar(correct[row["run"]], correct[reference])
            row[f"only_this/only_ref"], row["p_vs_ref"] = f"{x}/{y}", round(p, 4)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(base, "summary.csv"), index=False)
    return df
