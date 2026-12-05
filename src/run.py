"""One runner for every experiment. Each run = a reference system + switches.

  python3 src/run.py --system llm    --prompt fixed --split dev
  python3 src/run.py --system rag    --prompt fixed --split dev [--samples 5]
  python3 src/run.py --system medrag --prompt fixed --split dev [--case oracle] [--kg-evidence oracle]

Switches (each experiment in EXPERIMENTS.md changes exactly one against a named baseline):
  --system      llm | rag | medrag          which evidence is in the prompt
  --prompt      original | fixed            MedRAG's prompt, or the format-fixed one (Part 1)
  --case        retrieved | oracle          top-1 similar case, or the most similar case of the true disease (Step A1)
  --kg-evidence retrieved | oracle | candidates   MedRAG's KG retriever, the true disease's KG facts (Step A2),
                                            or KG facts for the diagnoses of the retrieved cases (R3)
  --retriever   dense | tfidf               case retriever: MedRAG's embedding, or TF-IDF on Case Text (R1)
  --case-select nearest | distinct          top-k cases, or best case per distinct diagnosis (R2)
  --case-k      1 | 3                       number of retrieved cases in the prompt (Step C2)
  --case-use    plain | compare             MedRAG's wording, or "compare the patient with each case" (Step C2)
  --kg          original | repaired         MedRAG's KG, or the repaired KG (Step B; see src/kg.py)
  --kg-retriever medrag | profile | whole | symptom   default: medrag for original, profile for repaired
  --kg-topn     1 | 3                       how many KG diseases are given
  --kg-use      hint | differential         MedRAG's KG sentence, or "check each candidate" (Step C)
  --input       once | medrag               patient text sent once (default), or the teammate adapter's
                                            record (codes + the same text in 6 fields), as in the milestone
  --samples N                               N answers per patient in one request (majority-vote check)
  --dry-run                                 build all prompts, report cache hits, no API calls

Output: results/<split>/<run name>/{config.json, predictions.jsonl, predictions.csv}
"""
import argparse
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # avoids an OpenBLAS fork deadlock in parallel runs
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import llm  # noqa: E402
from parse import normalise  # noqa: E402
from prompts import system_prompt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAG_RE = re.compile(r"\*\*Diagnosis\*\*:\s*(.*?)(?:\.|\n|$)")  # MedRAG's parser
KG_SENTENCE = ("Information from knowledge graph about relevant diagnoses, if you think the patient's disease is "
               "relevant from the suggestions provided by the atlas please refer to thoses details to distinguish "
               "similar diagnoses : ")  # MedRAG's wording, verbatim
CASE_COMPARE = ("The retrieved documents are the {k} most similar past patients, each with a confirmed diagnosis; "
                "they may have different diagnoses, and the most similar or most frequent one is not necessarily "
                "correct. Compare the new patient's findings with each retrieved patient and choose the diagnosis "
                "that fits the new patient's findings best.\n")
CASE_DISTINCT = ("The retrieved documents are past patients with confirmed diagnoses: the most similar past patient "
                 "for each of the {k} most likely candidate diagnoses, most similar first. The most similar one is not "
                 "necessarily correct. Compare the new patient's findings with each retrieved patient and choose the "
                 "diagnosis that fits the new patient's findings best.\n")
KG_CANDIDATES = ("Typical features of the candidate diagnoses, from the knowledge graph: {info}. Use these features to "
                 "tell the candidates apart.\n")
KG_DIFFERENTIAL = ("Candidate diagnoses suggested by the knowledge graph (they may be wrong), with their typical "
                   "features: {info}. Before giving the diagnosis, compare the patient's findings with each candidate "
                   "and with the retrieved case, and choose the label that fits the findings best, which may also be "
                   "a disease not listed here. Now complete the tasks in that format")


def default_retriever(a):
    return "medrag" if a.kg == "original" else "profile"


def run_name(a):
    parts = [a.system, a.prompt] + (["in-medrag"] if a.input == "medrag" else [])
    if a.system != "llm" and a.retriever != "dense":
        parts.append(f"ret-{a.retriever}")
    if a.system != "llm" and a.case_select != "nearest":
        parts.append(f"sel-{a.case_select}")
    if a.system != "llm" and a.case != "retrieved":
        parts.append(f"case-{a.case}")
    if a.system != "llm" and a.case_k != 1:
        parts.append(f"cases{a.case_k}")
    if a.system != "llm" and a.case_use != "plain":
        parts.append(f"use-{a.case_use}")
    if a.system == "medrag":
        if a.kg != "original":
            parts.append(f"kg-{a.kg}")
        if a.kg_retriever != default_retriever(a):
            parts.append(f"ret-{a.kg_retriever}")
        if a.kg_topn != 1:
            parts.append(f"top{a.kg_topn}")
        if a.kg_use != "hint":
            parts.append(f"use-{a.kg_use}")
        if a.kg_evidence != "retrieved":
            parts.append(f"kgev-{a.kg_evidence}")
    if a.samples > 1:
        parts.append(f"n{a.samples}")
    return "_".join(parts)


class Builder:
    """Builds the exact messages for one patient under a configuration."""

    def __init__(self, split, a):
        self.s, self.a = split, a
        self.sys = system_prompt(a.system, fixed=(a.prompt == "fixed"))
        self.kg = None
        if a.system == "medrag":
            from kg import KG
            self.kg = KG(a.kg)
            if a.kg_evidence == "retrieved":  # batch the embeddings once (cached)
                self.kg.prepare([split.tests[i]["Case Text"] for i in split.ids()])

    def evidence(self, pid):
        ev = {}
        if self.a.system in ("rag", "medrag"):
            j = self.s.oracle_doc(pid) if self.a.case == "oracle" else None
            if j is None:
                j = self.s.top_docs(pid, 1)[0]
                ev["case_fallback"] = self.a.case == "oracle"
            ev["case_index"], ev["case_label"] = int(j), self.s.doc_labels[j]
            if self.a.case_k > 1:  # top-k cases (the first one is the top-1 case above)
                pick = self.s.distinct_docs if self.a.case_select == "distinct" else self.s.top_docs
                ev["case_indices"] = pick(pid, self.a.case_k)
                ev["case_labels"] = [self.s.doc_labels[x] for x in ev["case_indices"]]
        if self.a.system == "medrag":
            if self.a.kg_evidence == "candidates":  # KG facts for the diagnoses of the retrieved cases
                labs = list(dict.fromkeys(ev.get("case_labels", [ev["case_label"]])))
                ev["kg_diseases"] = [l.replace(" ", "_") for l in labs]
                ev["kg_info"] = self.kg.info(ev["kg_diseases"])
            elif self.a.kg_evidence == "oracle":
                ev["kg_diseases"], ev["kg_info"] = self.kg.oracle(self.s.truth[pid])
            else:
                ev["kg_diseases"], ev["kg_info"] = self.kg.retrieve_case(
                    self.s.tests[pid]["Case Text"], top_n=self.a.kg_topn, method=self.a.kg_retriever)
        return ev

    def query(self, pid):
        case = self.s.tests[pid]
        return json.dumps(case) if self.a.input == "medrag" else json.dumps({"Case Text": case["Case Text"]})

    def doc(self, j):
        d = self.s.retrieved_doc(j)
        if self.a.input == "medrag":
            return d
        return {"Processed Diagnosis": d["Processed Diagnosis"], "Case Text": d["Case Text"]}

    def messages(self, pid, ev):
        query = self.query(pid)
        if self.a.system == "llm":
            user = f"{query}\nNow complete the tasks in that format"
        else:
            retrieved = [self.doc(j) for j in ev.get("case_indices", [ev["case_index"]])]
            compare = ""
            if self.a.case_use == "compare":
                tmpl = CASE_DISTINCT if self.a.case_select == "distinct" else CASE_COMPARE
                compare = tmpl.format(k=len(retrieved))
            if self.a.system == "rag":
                user = f"{query}\nRetrieved Documents: {retrieved}\n{compare}Now complete the tasks in that format"
            elif self.a.kg_evidence == "candidates":
                user = (f"{query}\nRetrieved Documents: {retrieved}\n{compare}"
                        f"{KG_CANDIDATES.format(info=ev['kg_info'])}Now complete the tasks in that format")
            elif self.a.kg_use == "differential":
                user = f"{query}\nRetrieved Documents: {retrieved}\n" + KG_DIFFERENTIAL.format(info=ev["kg_info"])
            else:
                user = (f"{query}\nRetrieved Documents: {retrieved}\n{compare}{KG_SENTENCE}{ev['kg_info']} "
                        f".Now complete the tasks in that format")
        return [{"role": "system", "content": self.sys}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["llm", "rag", "medrag"], required=True)
    ap.add_argument("--prompt", choices=["original", "fixed"], default="fixed")
    ap.add_argument("--case", choices=["retrieved", "oracle"], default="retrieved")
    ap.add_argument("--case-k", type=int, default=1)
    ap.add_argument("--case-use", choices=["plain", "compare"], default="plain")
    ap.add_argument("--kg", choices=["original", "repaired"], default="original")
    ap.add_argument("--kg-retriever", choices=["medrag", "profile", "whole", "symptom"], default=None)
    ap.add_argument("--kg-topn", type=int, default=1)
    ap.add_argument("--kg-use", choices=["hint", "differential"], default="hint")
    ap.add_argument("--kg-evidence", choices=["retrieved", "oracle", "candidates"], default="retrieved")
    ap.add_argument("--retriever", choices=["dense", "tfidf"], default="dense")
    ap.add_argument("--case-select", choices=["nearest", "distinct"], default="nearest")
    ap.add_argument("--input", choices=["once", "medrag"], default="once")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.kg_retriever = a.kg_retriever or default_retriever(a)

    split = data.load(a.split)
    split.retriever = a.retriever
    b = Builder(split, a)
    name = run_name(a)
    out = os.path.join(ROOT, "results", a.split, name)
    ids = split.ids(a.limit)

    if a.dry_run:
        msgs = {i: b.messages(i, b.evidence(i)) for i in ids}
        hits = sum(llm.is_cached(m, a.model, a.samples) for m in msgs.values())
        print(f"[{name}] dry run: {len(ids)} prompts built, {hits} cached, {len(ids) - hits} would call the API")
        return

    os.makedirs(out, exist_ok=True)
    json.dump({**vars(a), "name": name}, open(os.path.join(out, "config.json"), "w"), indent=2)
    lock, recs = threading.Lock(), {}
    jsonl = os.path.join(out, "predictions.jsonl")
    if os.path.exists(jsonl):
        for line in open(jsonl):
            r = json.loads(line)
            recs[r["id"]] = r

    def one(pid):
        ev = b.evidence(pid)
        r = llm.chat(b.messages(pid, ev), model=a.model, n=a.samples)
        raw = [(DIAG_RE.findall(t) or [""])[0] for t in r["texts"]]
        rec = {"id": pid, "true": split.truth[pid], "raw": raw, "norm": [normalise(d, t) for d, t in zip(raw, r["texts"])],
               "reports": r["texts"], "usage": r["usage"], "cached": r["cached"],
               **{k: v for k, v in ev.items() if k != "kg_info"}}
        with lock, open(jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    todo = [i for i in ids if i not in recs]
    print(f"[{name}] {len(recs)} done, {len(todo)} to run")
    from tqdm import tqdm
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in tqdm(as_completed([ex.submit(one, i) for i in todo]), total=len(todo), desc=name):
            try:
                r = fut.result()
                recs[r["id"]] = r
            except Exception as e:
                print(f"  FAILED: {e}")

    import pandas as pd
    rows = [recs[i] for i in ids if i in recs]
    pd.DataFrame({"Participant No.": [r["id"] for r in rows], "Generated Diagnosis": [r["raw"][0] for r in rows],
                  "Normalised Diagnosis": [r["norm"][0] for r in rows]}).to_csv(os.path.join(out, "predictions.csv"),
                                                                              index=False)
    print(f"[{name}] wrote {out} ({len(rows)}/{len(ids)})")


if __name__ == "__main__":
    main()
