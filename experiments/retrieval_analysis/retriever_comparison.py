"""Case-retriever comparison (all methods): Recall@1/3/5 of the true disease among the
top-K retrieved pool patients, for every retriever we compared. Uses cached embeddings; no LLM calls.

  python3 experiments/retrieval_analysis/retriever_comparison.py
  -> results/retriever_comparison.csv
"""
import ast
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import data  # noqa: E402
import llm  # noqa: E402


def tokens(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def bm25(q_texts, d_texts, k1=1.5, b=0.75):
    docs = [tokens(t) for t in d_texts]
    N, avg = len(docs), np.mean([len(d) for d in docs])
    df = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    idf = {w: np.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    tf = [{} for _ in docs]
    for j, d in enumerate(docs):
        for w in d:
            tf[j][w] = tf[j].get(w, 0) + 1
    L = np.array([len(d) for d in docs])
    S = np.zeros((len(q_texts), N))
    for i, q in enumerate(q_texts):
        for w in set(tokens(q)):
            if w not in idf:
                continue
            f = np.array([t.get(w, 0) for t in tf])
            S[i] += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * L / avg))
    return S


def jaccard(q_sets, d_sets):
    return np.array([[len(q & d) / max(len(q | d), 1) for d in d_sets] for q in q_sets])


def rrf(*score_mats, k=60):
    out = 0
    for S in score_mats:
        ranks = np.argsort(np.argsort(-S, axis=1, kind="stable"), axis=1, kind="stable")
        out = out + 1.0 / (k + ranks + 1)
    return out


def norm(E):
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def main():
    rows = []
    for split, sname in (("dev", "natural"), ("balanced", "balanced")):
        s = data.load(split)
        ids = s.ids()
        truth = np.array([s.truth[i] for i in ids])
        labels = np.array(s.doc_labels)
        q_text = [s.tests[i]["Case Text"] for i in ids]
        d_text = [d["Case Text"] for d in s.docs]
        s.retriever = "tfidf"
        S_tfidf = np.stack([s.scores(i) for i in ids])
        S_full = np.stack([s.doc_emb @ s.case_emb[i] for i in ids])  # MedRAG: embedding of the whole record
        S_case = llm.embed(q_text) @ llm.embed(d_text).T  # embedding of the case text only (unit-length vectors)
        ev = lambda c: set(ast.literal_eval(c["Evidences"])) if isinstance(c["Evidences"], str) else set(c["Evidences"])
        S_jac = jaccard([ev(s.tests[i]) for i in ids], [ev(d) for d in s.docs])
        retrievers = {
            "dense, full record (MedRAG)": S_full,
            "dense, case text only": S_case,
            "TF-IDF, case text (RC-RAG)": S_tfidf,
            "BM25, case text": bm25(q_text, d_text),
            "Jaccard over finding sets": S_jac,
            "RRF of dense full record + TF-IDF + Jaccard": rrf(S_full, S_tfidf, S_jac),
        }
        for name, S in retrievers.items():
            top = labels[np.argsort(-S, axis=1, kind="stable")[:, :5]]
            row = {"split": sname, "retriever": name}
            for k in (1, 3, 5):
                row[f"R@{k}"] = round(100 * np.mean([t in r[:k] for t, r in zip(truth, top)]), 1)
            rows.append(row)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(ROOT, "results", "retriever_comparison.csv"), index=False)


if __name__ == "__main__":
    main()
