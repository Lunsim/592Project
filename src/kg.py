"""Knowledge-graph evidence for MedRAG.

  KG("original")              MedRAG's released DDXPlus KG (knowledge graph of DDXPlus.xlsx)
  kg.retrieve(text, top_n=1)  label-free retrieval, a port of the teammate's
                              KG_Retrieve.get_relevant_disease_info (same preprocessing, same
                              0.5 cosine threshold, same 5 matched facts, same ranking/formatting)
                              -> (diseases, info_text)
  kg.oracle(label)            facts of the true disease, same formatting (upper-bound analysis only)

  KG("repaired")              MedRAG's hand-written facts only (rows 0-213 of the xlsx): one node per disease
                              (duplicate spellings merged), no per-patient pain values, a category for every
                              disease (from the metric hierarchy), plus a short hand-written entry for
                              Localized edema in the same style. DDXPlus's release_conditions.json is NOT
                              used: it is the generator's specification and gives away the label.
  kg.prepare(texts) / kg.retrieve_case(text, top_n, method)   label-free retrieval for either KG
"""
import os
import re
import string

import numpy as np
import pandas as pd

from labels import canonical

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KG_XLSX = os.path.join(ROOT, "data", "final_split", "dataset", "knowledge graph of DDXPlus.xlsx")
KG_EMB = os.path.join(ROOT, "data", "final_split", "Embeddings_saved", "CP_KG_embeddings", "KG_embeddings.npy")


def preprocess(text):
    """Same as KG_Retrieve.preprocess_text."""
    from nltk.tokenize import word_tokenize
    if pd.isna(text):
        return ""
    text = re.sub(r"\(.*?\)", "", text).strip().replace("_", " ").lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(word_tokenize(text))


def node_label(node):
    """KG disease node -> canonical label (handles the KG's spelling variants)."""
    c = canonical(node.replace("__", "_").replace("_", " ").replace("guillainbarré", "guillain barre"))
    return {"boerhaave": "boerhaave syndrome"}.get(c, c)


LOCALIZED_EDEMA = [  # hand-written, same style and length as MedRAG's curated entries
    ("has_symptomatology", "Swelling of one area of the body, often the legs, ankles or feet, sometimes painful or heavy"),
    ("has_anamnesis", "Heart failure, kidney or liver disease, venous insufficiency, or a recent injury"),
    ("has_exposure", "Medications that cause fluid retention, prolonged standing or sitting"),
    ("has_therapy", "Treat the underlying cause, elevation, compression and diuretics if indicated"),
]
CURATED_ROWS = 214  # rows 0-213 of the xlsx are MedRAG's hand-written facts; 214-244 is_a; 245+ per-patient values


def repaired_kg():
    from evaluate import DIAG2CAT_49
    kg = pd.read_excel(KG_XLSX, usecols=["subject", "relation", "object"]).loc[:CURATED_ROWS - 1]
    kg = kg[kg.relation != "is_a"].copy()
    kg["subject"] = kg.subject.map(lambda x: node_label(x).replace(" ", "_"))
    kg = pd.concat([kg, pd.DataFrame([("localized_edema", r, o) for r, o in LOCALIZED_EDEMA],
                                     columns=["subject", "relation", "object"])])
    isa = [(lab.replace(" ", "_"), "is_a", cat[1]) for lab, cat in DIAG2CAT_49.items()]
    return pd.concat([kg, pd.DataFrame(isa, columns=["subject", "relation", "object"])]).drop_duplicates()


class KG:
    def __init__(self, source="original"):
        self.source = source
        if source == "repaired":
            self.kg = repaired_kg()
            self.facts_df = self.kg[self.kg.relation != "is_a"].reset_index(drop=True)
            return
        kg = pd.read_excel(KG_XLSX, usecols=["subject", "relation", "object"])
        kg["object_preprocessed"] = kg.apply(
            lambda r: preprocess(r["object"]) if r["relation"] != "is_a" else None, axis=1)
        self.kg = kg
        self.nodes = kg["object_preprocessed"].dropna().unique().tolist()
        emb = np.load(KG_EMB)
        self.node_emb = emb[: len(self.nodes)]

    # -------------------------------------------------------------- formatting
    def facts(self, disease):
        rows = self.kg[self.kg.subject == disease]
        out = []
        for rel in rows.relation.drop_duplicates():
            for _, f in rows[rows.relation == rel].head(5).iterrows():
                out.append(f"{rel.replace('_', ' ')}: {f['object']}")
        return out

    def info(self, diseases):
        parts = [f"{d}: " + "; ".join(fs) for d in diseases if (fs := self.facts(d))]
        return " | ".join(parts) if parts else None

    # -------------------------------------------------------------- retrieval
    def query_text(self, case_text):
        # her module reads the case CSV as ISO-8859-1 although it is UTF-8; mimic it for exact reproduction
        return preprocess(case_text.encode("utf-8").decode("latin-1"))

    def match_nodes(self, query_emb, n=5):
        q = query_emb / np.linalg.norm(query_emb)
        e = self.node_emb / np.linalg.norm(self.node_emb, axis=1, keepdims=True)
        sims = e @ q
        out = []
        for i in sims.argsort()[::-1]:
            if sims[i] <= 0.5:
                break
            if self.nodes[i] not in out:
                out.append(self.nodes[i])
            if len(out) == n:
                break
        return out

    def rank(self, matched):
        rows = self.kg[self.kg.object_preprocessed.isin(matched) & (self.kg.relation != "is_a")]
        if rows.empty:
            return []
        return list(rows.groupby("subject")["object_preprocessed"].nunique().sort_values(ascending=False).index)

    def retrieve(self, query_emb, top_n=1, n=5):
        diseases = self.rank(self.match_nodes(query_emb, n))[:top_n]
        return diseases, self.info(diseases)

    # -------------------------------------------------------------- label-free retrieval, both KGs
    def _fact_emb(self):
        if not hasattr(self, "_fe"):
            from llm import embed
            self._fe = embed([f"{r.relation.replace('has_', '')}: {r.object}" for r in self.facts_df.itertuples()])
            self._fe /= np.linalg.norm(self._fe, axis=1, keepdims=True)
        return self._fe

    @staticmethod
    def findings(case_text):
        """Split the rendered case text into single findings (one question + its answer each)."""
        m = re.search(r"Chief complaint: (.*?\?)\s*Symptoms: (.*?)\s*Medical history and risk factors: (.*)$", case_text)
        if not m:
            return [case_text]
        parts = [m.group(1)]
        for block in (m.group(2), m.group(3)):
            parts += re.split(r"(?<=\.)\s+(?=[A-Z])", block)
        return [p.strip() for p in parts if len(p.strip()) > 3]

    def prepare(self, case_texts):
        """Batch all embeddings needed for retrieve_case (cached in results/cache)."""
        from llm import embed
        if self.source == "original":
            embed([self.query_text(t) for t in case_texts])
        else:
            embed(list(case_texts))
            self._fact_emb()

    def retrieve_case(self, case_text, top_n=1, method="profile"):
        from llm import embed
        if self.source == "original":  # MedRAG's retriever (whole case text, 5 facts, threshold 0.5)
            return self.retrieve(embed([self.query_text(case_text)])[0], top_n=top_n)
        fe, subj = self._fact_emb(), self.facts_df.subject.values
        diseases = sorted(set(subj))
        if method in ("whole", "profile"):  # whole case text vs every fact
            q = embed([case_text])[0]
            sims = fe @ (q / np.linalg.norm(q))
            agg = np.max if method == "whole" else np.mean  # profile: mean over the disease's facts (best on dev)
            score = {d: agg(sims[subj == d]) for d in diseases}
        else:  # symptom-level: each finding votes for the diseases of its 3 nearest facts, weighted by similarity
            f = embed(self.findings(case_text))
            f /= np.linalg.norm(f, axis=1, keepdims=True)
            sims = f @ fe.T
            score = dict.fromkeys(diseases, 0.0)
            for row in sims:
                for j in np.argsort(-row)[:3]:
                    score[subj[j]] += row[j]
        ranked = sorted(diseases, key=lambda d: -score[d])[:top_n]
        return ranked, self.info(ranked)

    def oracle(self, label):
        """Facts of every KG node that names the true disease (duplicates merged), for the oracle run."""
        nodes = [s for s in self.kg.subject.unique() if node_label(s) == label and self.facts(s)]
        nodes.sort(key=lambda s: -len(self.facts(s)))  # main node first
        return nodes, self.info(nodes)
