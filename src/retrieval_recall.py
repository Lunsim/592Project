"""Case-retrieval Recall@K: share of test patients whose true disease appears among the labels of the
top-K retrieved training cases, plus accuracy of a majority vote over those K labels. No API calls
once the split's embeddings are cached.

Usage: python3 src/retrieval_recall.py --split dev [--out results/dev/retrieval_recall.csv]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = data.load(a.split)
    labels = np.array(s.doc_labels)
    rows = []
    for k in map(int, a.ks.split(",")):
        top = {i: labels[s.top_docs(i, k)] for i in s.ids()}
        hit = np.mean([s.truth[i] in set(top[i]) for i in s.ids()])
        maj = np.mean([pd.Series(top[i]).mode()[0] == s.truth[i] for i in s.ids()])
        rows.append({"K": k, "Recall@K": round(100 * hit, 2), "Majority-vote acc@K": round(100 * maj, 2)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    out = a.out or os.path.join(ROOT, "results", a.split, "retrieval_recall.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
