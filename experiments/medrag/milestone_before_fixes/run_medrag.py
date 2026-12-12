"""Run the teammate's MedRAG pipeline (KG + RAG) with two changes:

  1. Retrieval embeds the training-case *contents* (her cached document_embeddings.npy
     embedded the file paths, which made retrieval effectively random).
  2. Cases run in parallel (her loop is sequential: ~13 s/case x 551 = ~2 h).

Everything else is hers, unchanged: the KG retrieval (KG_Retrieve.get_relevant_disease_info,
match_n=5, top_n=1), the system prompt (read from her main_MedRAG.py), the user-prompt
template, the retrieved-case fields, the query (json.dumps of the test case), and the parser.

Usage:
  python3 experiments/medrag/milestone_before_fixes/run_medrag.py
(defaults: --split data/final_split --outdir results/milestone --model gpt-6-luna)
(embeddings are shared with run_baselines.py through <split>/emb_*.npy)
"""
import argparse
import ast
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HER_CODE = os.path.join(ROOT, "teammate", "Final_project", "MedRAG")
from run_baselines import (DIAG_RE, MEDRAG_DOC_KEYS, cached_embeddings, filter_doc,  # noqa: E402
                           load_api_key, with_retry)


def her_system_prompt():
    """Extract get_system_prompt_for_RAGKG() from her main_MedRAG.py without running the module."""
    src = open(os.path.join(HER_CODE, "main_MedRAG.py")).read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "get_system_prompt_for_RAGKG")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "main_MedRAG.py", "exec"), ns)
    return ns["get_system_prompt_for_RAGKG"]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=os.path.join(ROOT, "data", "final_split"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "milestone"))
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    split, outdir = os.path.abspath(args.split), os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    load_api_key()
    from openai import OpenAI
    client = OpenAI()

    # Her KG module reads ./dataset/... and ./Embeddings_saved/... relative to the cwd.
    os.chdir(split)
    sys.path.insert(0, HER_CODE)
    import KG_Retrieve  # noqa: E402
    KG_Retrieve.print = lambda *a, **k: None  # silence per-case debug prints
    system_prompt = her_system_prompt()

    gt = pd.read_csv(os.path.join(split, "ground_truth.csv"))
    true_by_id = {int(r.PATIENT_ID): r.PATHOLOGY for r in gt.itertuples()}
    all_ids = sorted(true_by_id)
    ids = all_ids[: args.limit] if args.limit else all_ids
    tests = {i: json.load(open(os.path.join(split, "test", f"participant_{i}.json"))) for i in all_ids}

    train_dir = os.path.join(split, "train")
    names = sorted(os.listdir(train_dir), key=lambda n: int(re.findall(r"\d+", n)[0]))
    docs = [json.load(open(os.path.join(train_dir, n))) for n in names]
    doc_emb = cached_embeddings(client, [json.dumps(d) for d in docs], os.path.join(split, "emb_train.npy"))
    q_emb = cached_embeddings(client, [json.dumps(tests[i]) for i in all_ids], os.path.join(split, "emb_test.npy"))
    q_by_id = dict(zip(all_ids, q_emb))

    tag = f"medrag_{args.model}_top1"
    jsonl = os.path.join(outdir, f"{tag}.jsonl")
    done = {}
    if os.path.exists(jsonl):
        for line in open(jsonl):
            r = json.loads(line)
            done[r["Participant No."]] = r
    todo = [i for i in ids if i not in done]
    print(f"[{tag}] {len(done)} done, {len(todo)} to run")
    lock = threading.Lock()

    def run(i):
        top = int(np.argmax(doc_emb @ q_by_id[i]))
        retrieved = [filter_doc(docs[top], "medrag")]
        kg_info = with_retry(lambda: KG_Retrieve.get_relevant_disease_info(i, n=5, top_n=1))
        prompt = (f"{json.dumps(tests[i])}\nRetrieved Documents: {retrieved}\nInformation from knowledge graph "
                  f"about relevant diagnoses, if you think the patient's disease is relevant from the suggestions "
                  f"provided by the atlas please refer to thoses details to distinguish similar diagnoses : "
                  f"{kg_info} .Now complete the tasks in that format")
        resp = with_retry(lambda: client.chat.completions.create(
            model=args.model, messages=[{"role": "system", "content": system_prompt},
                                        {"role": "user", "content": prompt}]))
        report = resp.choices[0].message.content or ""
        m = DIAG_RE.findall(report)
        rec = {"Participant No.": i, "Generated Diagnosis": m[0] if m else "", "True Diagnosis": true_by_id[i],
               "Generated report": report, "Retrieved Diagnoses": [docs[top].get("Processed Diagnosis")],
               "KG Disease": kg_info.split(":", 1)[0] if kg_info else None}
        with lock, open(jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run, i) for i in todo]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=tag):
            try:
                r = fut.result()
                done[r["Participant No."]] = r
            except Exception as e:
                print(f"  FAILED: {e}")

    rows = [done[i] for i in ids if i in done]
    csv = os.path.join(outdir, f"{tag}.csv")
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"wrote {csv} ({len(rows)}/{len(ids)} cases, {sum(1 for r in rows if not r['Generated Diagnosis'])} unparsed)")


if __name__ == "__main__":
    main()
