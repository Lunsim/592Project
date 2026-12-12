"""Analyses on saved runs. No API calls.

  python3 src/analysis.py failures   # Exp A: failure types per system + MedRAG error decomposition
  python3 src/analysis.py cost       # Exp B: LLM calls / tokens per case (tiktoken o200k_base estimate)
  python3 src/analysis.py normalise  # Exp C1a: re-score saved outputs after src/parse.normalise

Outputs go to results/milestone/analysis/.
"""
import argparse
import ast
import collections
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluate import score  # noqa: E402
from labels import canonical  # noqa: E402
from parse import classify, normalise  # noqa: E402

SPLIT = os.path.join(ROOT, "data", "final_split")
RES = os.path.join(ROOT, "results", "milestone")  # analyses of the milestone runs
OUT = os.path.join(RES, "analysis")
SYSTEMS = {"LLM-only": "llm_gpt-6-luna", "Naive RAG": "rag_gpt-6-luna_top1", "MedRAG": "medrag_gpt-6-luna_top1"}
TYPES = ["valid", "parse_miss", "multiple", "hedged", "synonym", "refusal", "empty", "out_of_list"]


def load(tag):
    rows = [json.loads(l) for l in open(os.path.join(RES, f"{tag}.jsonl"))]
    return sorted(rows, key=lambda r: r["Participant No."])


def truth():
    gt = pd.read_csv(os.path.join(SPLIT, "ground_truth.csv"))
    return {int(r.PATIENT_ID): ast.literal_eval(r.Filtered_Diagnoses) for r in gt.itertuples()}


def l3(pred, true_list):
    return score(pred or "", true_list, fix_unknown=True)[2]


def to_label(x):
    """KG node / retrieved-case label -> canonical label (keeps labels outside MedRAG's list, e.g. localized edema)."""
    if not x:
        return None
    c = canonical(str(x).replace("_", " "))
    return {"boerhaave": "boerhaave syndrome"}.get(c, c)


# ---------------------------------------------------------------- Exp A
def failures():
    gt = truth()
    tab, rec = {}, {}
    for name, tag in SYSTEMS.items():
        c, fixable = collections.Counter(), collections.Counter()
        for r in load(tag):
            t = classify(r["Generated Diagnosis"], r["Generated report"])
            c[t] += 1
            if t != "valid" and l3(normalise(r["Generated Diagnosis"], r["Generated report"]), gt[r["Participant No."]]):
                fixable[t] += 1
            if t == "refusal":
                rec.setdefault(name, collections.Counter())[r["True Diagnosis"]] += 1
        tab[name] = {t: f"{c[t]} ({fixable[t]})" if t != "valid" else str(c[t]) for t in TYPES}
        tab[name]["not valid"] = sum(c.values()) - c["valid"]
    df = pd.DataFrame(tab)
    print("Exp A.1  Output types, n=551.  'k (j)': k answers of this type, j of them correct after normalising\n")
    print(df.to_string())
    print("\nTrue label of refused cases:", {k: dict(v) for k, v in rec.items()})
    df.to_csv(os.path.join(OUT, "A1_output_types.csv"))

    # A.2: MedRAG error decomposition by evidence quality
    rows = []
    for r in load(SYSTEMS["MedRAG"]):
        t = gt[r["Participant No."]]
        tl = canonical(r["True Diagnosis"])
        ret = to_label(r["Retrieved Diagnoses"][0]) == tl
        kg = to_label(r["KG Disease"])
        rows.append({"retrieved case": "correct" if ret else "wrong",
                     "KG hint": "empty" if kg is None else ("correct" if kg == tl else "wrong"),
                     "final": l3(r["Generated Diagnosis"], t),
                     "final_norm": l3(normalise(r["Generated Diagnosis"], r["Generated report"]), t),
                     "kg_label": kg, "true": tl})
    d = pd.DataFrame(rows)
    grp = d.groupby(["retrieved case", "KG hint"])
    g = grp.final.agg(n="size", correct="sum")
    g["wrong"] = g.n - g.correct
    g["error rate %"] = (100 * g.wrong / g.n).round(1)
    g["wrong after normaliser"] = g.n - grp.final_norm.sum()
    g["error % after normaliser"] = (100 * g["wrong after normaliser"] / g.n).round(1)
    print("\nExp A.2  MedRAG errors by evidence quality (final answer scored at L3, strict)\n")
    print(g.to_string())
    g.to_csv(os.path.join(OUT, "A2_medrag_error_decomposition.csv"))

    # A.3: KG hint concentration (is the KG retriever biased towards a few diseases?)
    kgc = d.kg_label.value_counts(dropna=False)
    tc = d.true.value_counts()
    k3 = pd.DataFrame({"KG suggests": kgc, "true count": tc}).fillna(0).astype(int)
    k3["KG precision %"] = [round(100 * ((d.kg_label == k) & (d.true == k)).sum() / max(n, 1), 1)
                            for k, n in zip(k3.index, k3["KG suggests"])]
    k3 = k3.sort_values("KG suggests", ascending=False)
    print(f"\nExp A.3  KG hint top-1 accuracy: {100 * (d.kg_label == d.true).mean():.1f}%;  "
          f"empty: {d.kg_label.isna().sum()};  distinct diseases suggested: {d.kg_label.nunique()} of 49")
    print(k3.head(8).to_string())
    k3.to_csv(os.path.join(OUT, "A3_kg_hint_distribution.csv"))


# ---------------------------------------------------------------- Exp B
def cost():
    import tiktoken
    import types
    import data
    from kg import KG
    from run import Builder
    enc = tiktoken.get_encoding("o200k_base")
    ntok = lambda s: len(enc.encode(s))
    split, kg = data.load("dev"), KG()
    mode = {"LLM-only": "llm", "Naive RAG": "rag", "MedRAG": "medrag"}

    out = []
    for name, tag in SYSTEMS.items():
        # the milestone setting: original prompt, original input format, KG disease as recorded in the run
        cfg = types.SimpleNamespace(system=mode[name], prompt="original", input="medrag", case="retrieved",
                                    kg="original", kg_evidence="oracle", samples=1)
        b = Builder(split, cfg)
        inp, outp = [], []
        for r in load(tag):
            i = r["Participant No."]
            ev = b.evidence(i)
            if name == "MedRAG":
                ev["kg_info"] = kg.info([r["KG Disease"]]) if r["KG Disease"] else None
            m = b.messages(i, ev)
            inp.append(sum(ntok(x["content"]) for x in m))
            outp.append(ntok(r["Generated report"] or ""))
        out.append({"system": name, "LLM calls/case": 1,
                    "embedding calls/case": {"LLM-only": 0, "Naive RAG": 1, "MedRAG": 4}[name],
                    "input tok/case": round(np.mean(inp)), "output tok/case": round(np.mean(outp)),
                    "total tok/case": round(np.mean(inp) + np.mean(outp)),
                    "output tok median": int(np.median(outp))})
    df = pd.DataFrame(out)
    print("Exp B  Cost per case (tokens estimated with tiktoken o200k_base; real usage logged from now on)\n")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUT, "B_cost.csv"), index=False)


# ---------------------------------------------------------------- Exp C1a
def normalise_runs():
    from evaluate import evaluate
    rows = []
    for name, tag in SYSTEMS.items():
        recs = load(tag)
        df = pd.DataFrame({"Participant No.": [r["Participant No."] for r in recs],
                           "Generated Diagnosis": [normalise(r["Generated Diagnosis"], r["Generated report"])
                                                   for r in recs]})
        path = os.path.join(OUT, f"C1a_{tag}_normalised.csv")
        df.to_csv(path, index=False)
        for variant, p in [("raw", os.path.join(RES, f"{tag}.csv")), ("+ normaliser", path)]:
            res = evaluate(p, os.path.join(SPLIT, "ground_truth.csv"))
            for proto in ["medrag", "strict"]:
                n, (a, b, c) = res[proto]
                rows.append({"system": name, "output": variant, "protocol": proto, "n": n,
                             "L1": round(100 * a, 2), "L2": round(100 * b, 2), "L3": round(100 * c, 2),
                             "pred_rate": round(100 * res["pred_rate"], 2)})
    df = pd.DataFrame(rows)
    print("Exp C1a  Normaliser applied to saved outputs (0 API calls)\n")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUT, "C1a_normaliser.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["failures", "cost", "normalise", "all"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("failures", failures), ("cost", cost), ("normalise", normalise_runs)]:
        if a.what in (name, "all"):
            fn()
            print()


# ---------------------------------------------------------------- new runs (results/<split>/<run>/)
def output_types(split, runs):
    """Answer types (src/parse.classify) for runs made by src/run.py."""
    tab = {}
    for name in runs:
        p = os.path.join(ROOT, "results", split, name, "predictions.jsonl")
        recs = {r["id"]: r for r in map(json.loads, open(p))}.values()
        c = collections.Counter(classify(r["raw"][0], r["reports"][0]) for r in recs)
        tab[name] = {t: c[t] for t in TYPES} | {"not valid": sum(c.values()) - c["valid"]}
    return pd.DataFrame(tab)


def kg_hits(split="dev"):
    """Step B, part 1: how often each KG retriever finds the true disease (hit@1, hit@3). Embeddings only."""
    import data
    from kg import KG, node_label
    s = data.load(split, with_embeddings=False)
    texts = {i: s.tests[i]["Case Text"] for i in s.ids()}
    rows = []
    for source, method in [("original", "medrag"), ("repaired", "whole"), ("repaired", "profile"), ("repaired", "symptom")]:
        kg = KG(source)
        kg.prepare(list(texts.values()))
        h1 = h3 = empty = 0
        for i, t in texts.items():
            ranked, _ = kg.retrieve_case(t, top_n=3, method=method)
            labs = [node_label(d) for d in ranked]
            h1 += bool(labs) and labs[0] == s.truth[i]
            h3 += s.truth[i] in labs
            empty += not labs
        n = len(texts)
        rows.append({"KG": source, "retriever": method, "hit@1": round(100 * h1 / n, 1), "hit@3": round(100 * h3 / n, 1),
                     "empty": empty})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results", split), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", split, "kg_retrieval_hits.csv"), index=False)
    return df


def knn_baseline(split="dev"):
    """R0: no-LLM floor. Predict the label of retrieved training cases (1-NN, and majority of the top 3)."""
    import data
    from evaluate import DIAG2CAT_49
    s = data.load(split)
    rows = []
    for ret in ["dense", "tfidf"]:
        s.retriever = ret
        for name, pick in [("1-NN", lambda i: s.doc_labels[s.top_docs(i, 1)[0]]),
                           ("majority of top 3", lambda i: pd.Series([s.doc_labels[j] for j in s.top_docs(i, 3)]).mode()[0])]:
            sc = np.array([score(pick(i), s.truth_list[i], True, DIAG2CAT_49) for i in s.ids()])
            rows.append({"retriever": ret, "rule": name, "n": len(sc),
                         **{f"L{k + 1}": round(100 * sc[:, k].mean(), 2) for k in range(3)}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", split, "R0_knn_baseline.csv"), index=False)
    return df
