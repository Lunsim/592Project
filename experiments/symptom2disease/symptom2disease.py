"""Second dataset: Symptom2Disease (gretelai/symptom_to_diagnosis), free-text symptom descriptions, 22 diagnoses.

  python3 experiments/symptom2disease/symptom2disease.py split                 # build pool/test split (no API)
  python3 experiments/symptom2disease/symptom2disease.py recall                # Recall@K, dense vs TF-IDF (embedding calls only)
  python3 experiments/symptom2disease/symptom2disease.py run SYSTEM [--limit N]   # SYSTEM: llm | rag-dense | rag-tfidf | rc-rag
  python3 experiments/symptom2disease/symptom2disease.py eval                  # accuracy, McNemar, tokens -> results/s2d/summary.json

Same prompt as the paper's fixed prompt (label list swapped), same case format, same comparison instruction.
Near-duplicate descriptions (TF-IDF cosine >= 0.9, connected groups) are kept on one side of the split.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import llm  # noqa: E402
from prompts import COMMON_TAIL, OUTPUT_FORMAT  # noqa: E402
from run import CASE_COMPARE, DIAG_RE  # noqa: E402

DATA = os.path.join(ROOT, "data", "symptom2disease")
OUT = os.path.join(ROOT, "results", "symptom2disease")
N_TEST, SEED, DUP = 350, 42, 0.9


def load_rows():
    return [json.loads(l) for f in ("train.jsonl", "test.jsonl") for l in open(os.path.join(DATA, f))]


def build_split():
    from sklearn.feature_extraction.text import TfidfVectorizer
    rows = load_rows()
    texts = [r["input_text"].strip() for r in rows]
    X = TfidfVectorizer().fit_transform([t.lower() for t in texts])
    S = (X @ X.T).toarray()
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in np.argwhere(np.triu(S, 1) >= DUP):
        parent[find(a)] = find(b)
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    # stratified by label: shuffle groups, fill each label's test quota (proportional) with whole groups
    rng = np.random.default_rng(SEED)
    labels = sorted({r["output_text"] for r in rows})
    by_lab = {l: [g for g in groups.values() if rows[g[0]]["output_text"] == l] for l in labels}
    total = {l: sum(len(g) for g in gs) for l, gs in by_lab.items()}
    exact = {l: N_TEST * total[l] / len(rows) for l in labels}
    quota = {l: int(exact[l]) for l in labels}
    for l in sorted(labels, key=lambda x: exact[x] - quota[x], reverse=True)[:N_TEST - sum(quota.values())]:
        quota[l] += 1  # largest remainders
    test = []
    for l in labels:
        gs = [by_lab[l][i] for i in rng.permutation(len(by_lab[l]))]
        got = []
        for g in sorted(gs, key=len):  # singletons first keeps quotas exact
            if len(got) + len(g) <= quota[l]:
                got += g
        test += got
    test = sorted(test)
    pool = [i for i in range(len(rows)) if i not in set(test)]
    split = {"labels": labels, "pool": [{"text": texts[i], "label": rows[i]["output_text"]} for i in pool],
             "test": [{"id": k, "text": texts[i], "label": rows[i]["output_text"]} for k, i in enumerate(test)],
             "dup_groups_multi": sum(len(g) > 1 for g in groups.values()), "dup_threshold": DUP}
    xs = X[test] @ X[pool].T
    split["max_test_pool_cos"] = float(xs.max())
    os.makedirs(OUT, exist_ok=True)
    json.dump(split, open(os.path.join(OUT, "split.json"), "w"), indent=1)
    print(f"pool {len(pool)}, test {len(test)}, labels {len(labels)}, "
          f"multi-member dup groups {split['dup_groups_multi']}, max test-pool cos {split['max_test_pool_cos']:.3f}")


def load_split():
    return json.load(open(os.path.join(OUT, "split.json")))


# ------------------------------------------------------------------ retrieval
class Retriever:
    def __init__(self, sp, kind):
        self.sp, self.kind = sp, kind
        pool = [d["text"] for d in sp["pool"]]
        if kind == "tfidf":  # same settings as the paper: unigrams + bigrams, sublinear tf, fitted on the pool
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(pool)
            self.P = self.vec.transform(pool)
        else:
            P = llm.embed(pool)
            self.P = P / np.linalg.norm(P, axis=1, keepdims=True)

    def scores(self, texts):
        if self.kind == "tfidf":
            return (self.vec.transform(texts) @ self.P.T).toarray()
        Q = llm.embed(texts)
        Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        return Q @ self.P.T

    def top(self, texts, k):
        S = self.scores(texts)
        return np.argsort(-S, axis=1, kind="stable")[:, :k]


def recall():
    sp = load_split()
    texts, truth = [t["text"] for t in sp["test"]], [t["label"] for t in sp["test"]]
    res = {}
    for kind in ("dense", "tfidf"):
        top = Retriever(sp, kind).top(texts, 5)
        labs = [[sp["pool"][j]["label"] for j in row] for row in top]
        res[kind] = {f"R@{k}": 100 * np.mean([t in l[:k] for t, l in zip(truth, labs)]) for k in (1, 3, 5)}
        res[kind]["vote@5"] = 100 * np.mean([max(set(l), key=l.count) == t for t, l in zip(truth, labs)])
        print(kind, {k: round(v, 1) for k, v in res[kind].items()})
    json.dump(res, open(os.path.join(OUT, "recall.json"), "w"), indent=1)


# ------------------------------------------------------------------ prompts
def system_prompt(sp, mode):
    task1 = ("1. Analyse the new patient case and assist with the diagnosis." if mode == "llm" else
             "1. Analyse and refer to the retrieved similar patients' cases which may be relevant to the diagnosis "
             "and assist with new patient cases.")
    rules = f"""2. The "Diagnosis" field must contain EXACTLY ONE label, copied character-for-character from this list (lowercase, as written):
{", ".join(sp["labels"])}.
   - Choose the single most likely diagnosis. Do not list several labels, and do not use ";" or ",".
   - Do not add qualifiers such as "suspected", "possible", "probable", "provisional", "(not confirmed)" or advice to the Diagnosis line. Put uncertainty, differential diagnoses and recommended tests in "Explanations of diagnose".
   - Always give one label from the list, even when uncertain. Never answer "none" or "no diagnosis"."""
    tail = COMMON_TAIL.format(diag_field='"Diagnosis"', diag_short="Diagnosis")
    fmt = OUTPUT_FORMAT.format(diag_slot="<exactly one label from the list>")
    return f"""
        You are a knowledgeable medical assistant with expertise in pain management.
        Your tasks are:
        {task1}
{rules}
{tail}
{fmt}"""


SYSTEMS = {  # name -> (retriever, k, compare)
    "llm": (None, 0, False),
    "rag-dense": ("dense", 1, False),
    "rag-tfidf": ("tfidf", 1, False),
    "rc-rag": ("tfidf", 5, True),
}

ALIASES = {"gerd": "gastroesophageal reflux disease", "acid reflux": "gastroesophageal reflux disease",
           "uti": "urinary tract infection", "asthma": "bronchial asthma", "chickenpox": "chicken pox",
           "varicella": "chicken pox", "peptic ulcer": "peptic ulcer disease", "typhoid fever": "typhoid",
           "dengue fever": "dengue", "adverse drug reaction": "drug reaction", "cold": "common cold"}


def normalise(raw, labels):
    t = " " + re.sub(r"[^a-z ]", " ", (raw or "").lower()) + " "
    t = re.sub(r"\s+", " ", t)
    found = []
    for lab in sorted(labels, key=len, reverse=True):
        for m in re.finditer(rf" {re.escape(lab)} ", t):
            found.append((m.start(), lab))
            t = t[:m.start()] + " " + "#" * len(lab) + t[m.end() - 1:]
    if not found:
        for a, lab in sorted(ALIASES.items(), key=lambda x: -len(x[0])):
            m = re.search(rf" {a} ", t)
            if m:
                found.append((m.start(), lab))
    return sorted(found)[0][1] if found else ""


def run(system, limit=None, workers=12):
    sp = load_split()
    tests = sp["test"][:limit]
    ret, k, compare = SYSTEMS[system]
    sysmsg = system_prompt(sp, "llm" if ret is None else "rag")
    tops = Retriever(sp, ret).top([t["text"] for t in tests], k) if ret else [[]] * len(tests)
    out = os.path.join(OUT, system)
    os.makedirs(out, exist_ok=True)

    def one(i):
        t = tests[i]
        query = json.dumps({"Case Text": t["text"]})
        if ret is None:
            user = f"{query}\nNow complete the tasks in that format"
        else:
            docs = [{"Processed Diagnosis": sp["pool"][j]["label"], "Case Text": sp["pool"][j]["text"]}
                    for j in tops[i]]
            cmp = CASE_COMPARE.format(k=len(docs)) if compare else ""
            user = f"{query}\nRetrieved Documents: {docs}\n{cmp}Now complete the tasks in that format"
        r = llm.chat([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}])
        txt = r["texts"][0]
        raw = (DIAG_RE.findall(txt) or [""])[0]
        if not raw:  # heading variant fallback
            m = re.search(r"\*\*Diagnos[^*]*\*\*:\s*(.+)", txt)
            raw = m.group(1) if m else ""
        return {"id": t["id"], "true": t["label"], "raw": raw, "pred": normalise(raw, sp["labels"]),
                "case_labels": [sp["pool"][j]["label"] for j in tops[i]], "usage": r["usage"],
                "cached": r["cached"], "report": txt}

    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(one, range(len(tests))))
    with open(os.path.join(out, "predictions.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    acc = 100 * np.mean([r["pred"] == r["true"] for r in recs])
    print(f"[{system}] n={len(recs)} acc={acc:.2f} unparsed={sum(not r['pred'] for r in recs)} "
          f"new_calls={sum(not r['cached'] for r in recs)}")


def mcnemar(a, b):
    from scipy.stats import binomtest
    gain = sum((not x) and y for x, y in zip(a, b))
    loss = sum(x and (not y) for x, y in zip(a, b))
    p = binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0
    return gain, loss, p


def evaluate():
    res = {}
    for s in SYSTEMS:
        p = os.path.join(OUT, s, "predictions.jsonl")
        if os.path.exists(p):
            res[s] = [json.loads(l) for l in open(p)]
    summ = {}
    for s, recs in res.items():
        ok = [r["pred"] == r["true"] for r in recs]
        tok = np.mean([r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in recs])
        summ[s] = {"n": len(recs), "acc": 100 * np.mean(ok), "tokens": float(tok),
                   "unparsed": sum(not r["pred"] for r in recs), "correct": ok}
        if s != "rag-dense" and "rag-dense" in res:
            summ[s]["vs_rag_dense"] = mcnemar([r["pred"] == r["true"] for r in res["rag-dense"]], ok)
        if s == "rc-rag" and "rag-tfidf" in res:
            summ[s]["vs_rag_tfidf"] = mcnemar([r["pred"] == r["true"] for r in res["rag-tfidf"]], ok)
            top_ok = [r["case_labels"][0] == r["true"] for r in recs]
            summ[s]["errors_top_case_right"] = sum(t and not o for t, o in zip(top_ok, ok))
            summ[s]["errors"] = sum(not o for o in ok)
            summ[s]["rescued"] = sum((not t) and o for t, o in zip(top_ok, ok))
            summ[s]["top_wrong"] = sum(not t for t in top_ok)
        if s.startswith("rag") or s == "rc-rag":
            top_ok = [r["case_labels"][0] == r["true"] for r in recs]
            summ[s]["err_top_wrong"] = sum((not t) and not o for t, o in zip(top_ok, ok))
            summ[s]["err_top_right"] = sum(t and not o for t, o in zip(top_ok, ok))
        print(s, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ[s].items() if k != "correct"})
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "recall", "run", "eval"])
    ap.add_argument("system", nargs="?")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"split": build_split, "recall": recall, "eval": evaluate}.get(a.cmd, lambda: run(a.system, a.limit))()
