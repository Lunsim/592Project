"""Load a split in the MedRAG file format (both splits use it).

  load(split) -> Split with
     tests  : {id: case dict}            (test/participant_{id}.json, no label)
     truth  : {id: canonical label}
     docs   : [train case dict]          (train/*.json, includes "Processed Diagnosis")
     doc_labels : [canonical label]
     case_emb / doc_emb : embeddings of json.dumps(case) / json.dumps(doc), as in MedRAG
"""
import ast
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from labels import canonical

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = {"dev": os.path.join(ROOT, "data", "final_split"),
          "balanced": os.path.join(ROOT, "data", "balanced_split")}

DOC_KEYS = [  # fields MedRAG main.py keeps for a retrieved case, same order
    "Processed Diagnosis",
    "Case Text",
    "Pain Presentation and Description Areas of pain as per physiotherapy input",
    "Pain descriptions and assorted symptoms (self-report) Associated symptoms include: parasthesia, numbness, weakness, tingling, pins and needles",
    "Pain/General Physiotherapist Treatments (Treatments\nSession No.: General Overview\n- Specific interventions/treatments)",
    "Pain Psychologist Treatments (Treatments)",
    "Pain Medicine Treatments (Treatments)",
]


@dataclass
class Split:
    name: str
    path: str
    tests: dict
    truth: dict
    truth_list: dict
    docs: list
    doc_labels: list
    case_emb: dict = field(default=None, repr=False)
    doc_emb: np.ndarray = field(default=None, repr=False)

    def ids(self, limit=None):
        ids = sorted(self.tests)
        return ids[:limit] if limit else ids

    def retrieved_doc(self, doc_index):
        d = self.docs[doc_index]
        return {k: d[k] for k in DOC_KEYS if k in d}

    retriever: str = "dense"

    def scores(self, pid):
        """Similarity of the test case to every training case.
        dense: text-embedding-3-large of json.dumps(record) (MedRAG).
        tfidf: TF-IDF (1-2 grams, sublinear tf) of the Case Text, fit on the training cases only."""
        if self.retriever == "dense":
            return self.doc_emb @ self.case_emb[pid]
        if not hasattr(self, "_tfidf"):
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([d["Case Text"] for d in self.docs])
            ids = sorted(self.tests)
            sims = (vec.transform([self.tests[i]["Case Text"] for i in ids]) @
                    vec.transform([d["Case Text"] for d in self.docs]).T).toarray()
            self._tfidf = dict(zip(ids, sims))
        return self._tfidf[pid]

    def top_docs(self, pid, k=1):
        return [int(j) for j in np.argsort(-self.scores(pid), kind="stable")[:k]]

    def distinct_docs(self, pid, k=5):
        """Most similar training case for each of the k most similar distinct diagnoses."""
        out, seen = [], set()
        for j in np.argsort(-self.scores(pid), kind="stable"):
            if self.doc_labels[j] not in seen:
                seen.add(self.doc_labels[j])
                out.append(int(j))
                if len(out) == k:
                    break
        return out

    def oracle_doc(self, pid):
        """Most similar training case whose label is the true label (None if the pool has none)."""
        same = [j for j, l in enumerate(self.doc_labels) if l == self.truth[pid]]
        if not same:
            return None
        sims = self.scores(pid)[same]
        return same[int(np.argmax(sims))]


def load(split, with_embeddings=True):
    path = SPLITS.get(split, split)
    gt = pd.read_csv(os.path.join(path, "ground_truth.csv"))
    truth = {int(r.PATIENT_ID): canonical(r.PATHOLOGY) for r in gt.itertuples()}
    truth_list = {int(r.PATIENT_ID): ast.literal_eval(r.Filtered_Diagnoses) for r in gt.itertuples()}
    tests = {i: json.load(open(os.path.join(path, "test", f"participant_{i}.json"))) for i in truth}
    tdir = os.path.join(path, "train")
    names = sorted((n for n in os.listdir(tdir) if n.endswith(".json")), key=lambda n: int(re.findall(r"\d+", n)[0]))
    docs = [json.load(open(os.path.join(tdir, n))) for n in names]
    s = Split(split, path, tests, truth, truth_list, docs, [canonical(d["Processed Diagnosis"]) for d in docs])
    if with_embeddings:
        s.doc_emb = _cached(path, "emb_train.npy", [json.dumps(d) for d in docs])
        ids = sorted(tests)
        s.case_emb = dict(zip(ids, _cached(path, "emb_test.npy", [json.dumps(tests[i]) for i in ids])))
    return s


def _cached(path, name, texts):
    """Split-level embedding matrix, stored next to the split (shared with the milestone runners)."""
    p = os.path.join(path, name)
    if os.path.exists(p):
        e = np.load(p)
        if len(e) == len(texts):
            return e
    from llm import embed
    e = embed(texts)
    np.save(os.path.join(path, name), e)
    return e
