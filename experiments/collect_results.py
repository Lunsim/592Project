"""Collect every number reported in the paper into results/paper/ (no API calls).

  python3 experiments/collect_results.py

Writes one folder, results/paper/:
  all_numbers.csv          every number, one row each (method, experiment, system, split, metric, value, source)
  main_results.csv         LLM-only, Naive RAG, MedRAG (+ voting), RC-RAG on both splits
  medrag_*.csv             MedRAG: oracle evidence, KG variants, KG retrieval, before the setup fixes
  rc_rag_*.csv             RC-RAG: ablations, KG added on top
  retrieval_*.csv, errors_by_top_retrieved_case.csv   retrieval analysis across methods
  symptom2disease_*.csv    second dataset

Accuracy = strict exact-disease accuracy (L3) after normalisation; L1 = top level of DDXPlus's hierarchy.
Gained/lost = patients only this system / only the parent gets right; p = exact McNemar test.
Inputs are the saved runs plus the CSVs written by the analysis scripts in experiments/ (see
experiments/README.md); run those first on a fresh checkout.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluate import mcnemar, score_run  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "paper")
ROWS = []  # long-format record of every number

# ------------------------------------------------------------------ run registry
# key: (display name, run folder, parent key for the McNemar test, paper table)
MEDRAG = "medrag_fixed"
RUNS = {
    # ---- section 1: MedRAG analysis
    "llm": ("LLM-only", "llm_fixed", MEDRAG, "Table 2 (main results)"),
    "rag": ("Naive RAG", "rag_fixed", MEDRAG, "Table 2 (main results)"),
    "medrag": ("MedRAG", MEDRAG, None, "Table 2 (main results)"),
    "medrag_sc5": ("MedRAG + self-consistency (vote of 5)", "medrag_fixed_n5", MEDRAG, "Table 2 (main results)"),
    "oracle_case": ("MedRAG with oracle case", "medrag_fixed_case-oracle", MEDRAG, "Table 1 (oracle)"),
    "oracle_kg": ("MedRAG with oracle KG facts", "medrag_fixed_kgev-oracle", MEDRAG, "Table 1 (oracle)"),
    "kg_repaired": ("MedRAG, repaired KG (profile retriever)", "medrag_fixed_kg-repaired", MEDRAG, "Table 3 (ablations)"),
    "kg_diff": ("MedRAG, repaired KG, top-3 as differential", "medrag_fixed_kg-repaired_top3_use-differential",
                MEDRAG, "Appendix (all runs)"),
    # ---- section 2: RC-RAG and other methods
    "lex1": ("Lexical retrieval (1 case)", "rag_fixed_ret-tfidf", "rag", "Table 3 (ablations)"),
    "cmp_dense3": ("Comparison, dense retrieval (3 cases)", "rag_fixed_cases3_use-compare", "rag", "Table 3 (ablations)"),
    "cmp_dense5": ("Comparison, dense retrieval (5 cases)", "rag_fixed_cases5_use-compare", "rag", "Appendix (all runs)"),
    "lex_cmp1": ("Lexical + comparison, k=1", "rag_fixed_ret-tfidf_use-compare", "lex1", "Table 3 (ablations)"),
    "lex_cmp3": ("Lexical + comparison, k=3", "rag_fixed_ret-tfidf_cases3_use-compare", "lex1", "Table 3 (ablations)"),
    "rcrag": ("RC-RAG (lexical + comparison, k=5)", "rag_fixed_ret-tfidf_cases5_use-compare", "lex1",
              "Tables 2-3 (main, ablations)"),
    "lex_cmp10": ("Lexical + comparison, k=10", "rag_fixed_ret-tfidf_cases10_use-compare", "lex1", "Table 3 (ablations)"),
    "diverse": ("Diverse candidates (5 diagnoses)", "rag_fixed_ret-tfidf_sel-distinct_cases5_use-compare", "lex1",
                "Table 3 (ablations)"),
    "rc3_kg": ("RC-RAG k=3 + MedRAG's KG", "medrag_fixed_ret-tfidf_cases3_use-compare", "lex_cmp3", "Table 3 (ablations)"),
    "rc5_kg": ("RC-RAG k=5 + MedRAG's KG", "medrag_fixed_ret-tfidf_cases5_use-compare", "rcrag", "Table 3 (ablations)"),
    "rc3_kgrep": ("RC-RAG k=3 + repaired KG", "medrag_fixed_ret-tfidf_cases3_use-compare_kg-repaired", "lex_cmp3",
                  "Table 3 (ablations)"),
    "diverse_kg": ("Diverse candidates + their KG facts",
                   "medrag_fixed_ret-tfidf_sel-distinct_cases5_use-compare_kg-repaired_kgev-candidates", "diverse",
                   "Table 3 (ablations)"),
}
MEDRAG_KEYS = ["llm", "rag", "medrag", "medrag_sc5", "oracle_case", "oracle_kg", "kg_repaired", "kg_diff"]
SPLITS = {"dev": "natural", "balanced": "balanced"}


def add(method, experiment, system, split, metric, value, source):
    ROWS.append({"method": method, "experiment": experiment, "system": system, "split": split,
                 "metric": metric, "value": value, "source": source})


def score_all():
    """{(key, split): (row, correct)} for every registered run that exists."""
    got = {}
    for split in SPLITS:
        for key, (name, folder, _, _) in RUNS.items():
            d = os.path.join(RES, split, folder)
            if not os.path.exists(os.path.join(d, "predictions.jsonl")):
                continue
            k = 5 if key == "medrag_sc5" else 1
            got[(key, split)] = score_run(d, k)
    return got


def method_of(key):
    return {"llm": "LLM-only", "rag": "Naive RAG"}.get(key, "MedRAG" if key in MEDRAG_KEYS else "RC-RAG")


def system_table(keys, got, experiment):
    rows = []
    for key in keys:
        name, folder, parent, table = RUNS[key]
        for split, sname in SPLITS.items():
            if (key, split) not in got:
                continue
            r, c = got[(key, split)]
            tok = r["prompt_tokens/case"] + r["completion_tokens/case"]
            row = {"system": name, "split": sname, "n": r["n"], "acc_L3": r["norm_L3"], "acc_L1": r["norm_L1"],
                   "tokens_per_patient": round(tok), "llm_calls_per_patient": r["calls/case"]}
            for ref_key, label in ((parent, "parent"), (MEDRAG_KEY, "medrag")):
                if ref_key and (ref_key, split) in got and ref_key != key:
                    g, l, p = mcnemar(c, got[(ref_key, split)][1])
                    row[f"vs_{label}"] = RUNS[ref_key][0]
                    row[f"vs_{label}_gained/lost"] = f"{g}/{l}"
                    row[f"vs_{label}_p"] = round(p, 4)
            row["run_folder"] = f"results/{split}/{folder}"
            row["paper_table"] = table
            rows.append(row)
            src, section = row["run_folder"], method_of(key)
            add(section, experiment, name, sname, "accuracy L3 (%)", row["acc_L3"], src)
            add(section, experiment, name, sname, "accuracy L1 (%)", row["acc_L1"], src)
            add(section, experiment, name, sname, "tokens per patient", row["tokens_per_patient"], src)
            for label in ("parent", "medrag"):
                if f"vs_{label}" in row:
                    add(section, experiment, name, sname, f"vs {row[f'vs_{label}']}: gained/lost",
                        row[f"vs_{label}_gained/lost"], src)
                    add(section, experiment, name, sname, f"vs {row[f'vs_{label}']}: McNemar p",
                        row[f"vs_{label}_p"], src)
    return pd.DataFrame(rows)


MEDRAG_KEY = "medrag"


def error_split(got):
    """Errors split by whether the top retrieved case has the true disease (natural split, Figure 4)."""
    rows = []
    for key in ["llm", "rag", "medrag", "cmp_dense3", "lex1", "rcrag"]:
        folder = RUNS[key][1]
        recs = {}
        for l in open(os.path.join(RES, "dev", folder, "predictions.jsonl")):
            r = json.loads(l)
            recs[r["id"]] = r
        correct = got[(key, "dev")][1]
        wrong = [i for i in recs if not correct[i]]
        if key == "llm":
            row = {"system": RUNS[key][0], "errors": len(wrong), "top_case_wrong": None, "top_case_right": None}
        else:
            top_right = [recs[i]["case_label"] == recs[i]["true"] for i in wrong]
            row = {"system": RUNS[key][0], "errors": len(wrong), "top_case_wrong": top_right.count(False),
                   "top_case_right": top_right.count(True)}
            if key == "rcrag":  # appendix: errors with all five cases right, rescues
                row["all_five_cases_right"] = sum(all(x == recs[i]["true"] for x in recs[i]["case_labels"])
                                                  for i in wrong)
                top_wrong = [i for i in recs if recs[i]["case_label"] != recs[i]["true"]]
                row["rescued_of_top_case_wrong"] = f"{sum(correct[i] for i in top_wrong)}/{len(top_wrong)}"
        rows.append(row)
        for m in ("errors", "top_case_wrong", "top_case_right", "all_five_cases_right", "rescued_of_top_case_wrong"):
            if row.get(m) is not None:
                add("Retrieval analysis", "errors by top retrieved case", row["system"], "natural",
                    m, row[m], f"results/dev/{folder}")
    df = pd.DataFrame(rows)
    for c in ("top_case_wrong", "top_case_right", "all_five_cases_right"):
        df[c] = df[c].astype("Int64")
    return df


def copy_csv(src, name, section, experiment, id_cols, split_col=None):
    df = pd.read_csv(os.path.join(RES, src))
    df.to_csv(os.path.join(OUT, name), index=False)
    for _, r in df.iterrows():
        system = " / ".join(str(r[c]) for c in id_cols)
        split = SPLITS.get(r[split_col], r[split_col]) if split_col else "natural"
        for m in df.columns:
            if m not in id_cols and m != split_col:
                add(section, experiment, system, split, m, r[m], f"results/{src}")
    return df


def scorable_answers():
    """Setup fixes (Appendix B): directly scorable answers of the fixed-prompt baselines (natural split)."""
    from parse import classify
    ok = total = 0
    for folder in ("llm_fixed", "rag_fixed", "medrag_fixed"):
        for l in open(os.path.join(RES, "dev", folder, "predictions.jsonl")):
            r = json.loads(l)
            ok += classify(r["raw"][0], r["reports"][0]) == "valid"
            total += 1
    add("MedRAG", "setup fixes", "fixed prompt (LLM-only, Naive RAG, MedRAG)", "natural",
        "directly scorable answers", f"{ok}/{total}", "results/dev/{llm,rag,medrag}_fixed")
    mil = pd.read_csv(os.path.join(RES, "milestone", "scores.csv"))
    for _, r in mil[mil.denominator == "strict"].iterrows():
        add("MedRAG", "setup fixes", "milestone (MedRAG's prompt): " + r["run"].split("_gpt")[0], "natural",
            "unscorable answers (%)", round(100 - r["pred_rate"], 2), "results/milestone/scores.csv")


def symptom2disease():
    d = os.path.join(RES, "symptom2disease")
    summ = json.load(open(os.path.join(d, "summary.json")))
    names = {"llm": "LLM-only", "rag-dense": "Naive RAG (dense)", "rag-tfidf": "Lexical RAG (TF-IDF, 1 case)",
             "rc-rag": "RC-RAG (TF-IDF, compare 5)"}
    rows = []
    for k, s in summ.items():
        row = {"system": names[k], "n": s["n"], "accuracy": round(s["acc"], 2), "tokens_per_patient": round(s["tokens"])}
        if "vs_rag_dense" in s:
            g, l, p = s["vs_rag_dense"]
            row["vs_naive_rag_gained/lost"], row["vs_naive_rag_p"] = f"{g}/{l}", round(p, 4)
        if "vs_rag_tfidf" in s:
            g, l, p = s["vs_rag_tfidf"]
            row["vs_lexical_rag_gained/lost"], row["vs_lexical_rag_p"] = f"{g}/{l}", round(p, 4)
        for m in ("err_top_wrong", "err_top_right", "rescued", "top_wrong"):
            if m in s:
                row[m] = s[m]
        row["run_folder"] = f"results/symptom2disease/{k}"
        rows.append(row)
        for m, v in row.items():
            if m not in ("system", "run_folder"):
                add("Symptom2Disease", "main results", row["system"], "test (350)", m, v, row["run_folder"])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "symptom2disease_results.csv"), index=False)
    rec = json.load(open(os.path.join(d, "recall.json")))
    rr = pd.DataFrame([{"retriever": k, **{m: round(v, 1) for m, v in r.items()}} for k, r in rec.items()])
    rr.to_csv(os.path.join(OUT, "symptom2disease_retrieval_recall.csv"), index=False)
    for _, r in rr.iterrows():
        for m in rr.columns[1:]:
            add("Symptom2Disease", "case retrieval recall", r["retriever"], "test (350)", m, r[m],
                "results/symptom2disease/recall.json")
    sp = json.load(open(os.path.join(d, "split.json")))
    for m, v in (("pool patients", len(sp["pool"])), ("test patients", len(sp["test"])),
                 ("diagnoses", len(sp["labels"])), ("near-duplicate groups (cos >= 0.9)", sp["dup_groups_multi"]),
                 ("max test-pool cosine", round(sp["max_test_pool_cos"], 3))):
        add("Symptom2Disease", "data", "split", "-", m, v, "results/symptom2disease/split.json")


def main():
    os.makedirs(OUT, exist_ok=True)
    got = score_all()
    t = lambda name: os.path.join(OUT, name)
    keys = ["llm", "rag", "medrag", "medrag_sc5", "rcrag"]
    system_table(keys, got, "main results").to_csv(t("main_results.csv"), index=False)

    # MedRAG
    system_table(["medrag", "oracle_case", "oracle_kg"], got, "oracle evidence").to_csv(t("medrag_oracle.csv"), index=False)
    system_table(["medrag", "kg_repaired", "kg_diff"], got, "better KG retrieval").to_csv(
        t("medrag_kg_variants.csv"), index=False)
    copy_csv("dev/kg_retrieval_hits.csv", "medrag_kg_retrieval_hits.csv", "MedRAG", "KG retrieval", ["KG", "retriever"])
    pd.read_csv(os.path.join(RES, "milestone", "scores.csv")).to_csv(t("medrag_before_setup_fixes.csv"), index=False)
    pd.read_csv(os.path.join(RES, "milestone", "analysis", "A1_output_types.csv")).to_csv(
        t("medrag_before_setup_fixes_answer_types.csv"), index=False)
    scorable_answers()

    # RC-RAG
    system_table(["lex1", "cmp_dense3", "cmp_dense5", "lex_cmp1", "lex_cmp3", "rcrag", "lex_cmp10", "diverse"], got,
                 "ablations").to_csv(t("rc_rag_ablations.csv"), index=False)
    system_table(["rc3_kg", "rc5_kg", "rc3_kgrep", "diverse_kg"], got, "KG added to RC-RAG").to_csv(
        t("rc_rag_with_kg.csv"), index=False)

    # retrieval analysis (all methods)
    copy_csv("retriever_comparison.csv", "retrieval_recall_by_retriever.csv", "Retrieval analysis",
             "case retrieval recall", ["retriever"], split_col="split")
    copy_csv("dev/R0_knn_baseline.csv", "retrieval_label_copy_baseline.csv", "Retrieval analysis",
             "label copying without an LLM", ["retriever", "rule"])
    error_split(got).to_csv(t("errors_by_top_retrieved_case.csv"), index=False)

    # second dataset
    symptom2disease()

    df = pd.DataFrame(ROWS)
    df.to_csv(os.path.join(OUT, "all_numbers.csv"), index=False)
    print(f"wrote {len(df)} numbers to {os.path.relpath(OUT, ROOT)}/all_numbers.csv")


if __name__ == "__main__":
    main()
