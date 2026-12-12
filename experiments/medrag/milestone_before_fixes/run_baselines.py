"""Baselines for DDXPlus, mirroring MedRAG's prompt/output/parsing:

  --mode llm : LLM only (no retrieval, no KG)
  --mode rag : LLM + basic RAG (top-k similar training cases, no KG)

Same as MedRAG main.py / main_MedRAG.py:
  * query = json.dumps(test case)
  * embeddings: text-embedding-3-large, inner-product search (== faiss IndexFlatIP)
  * system prompt = MedRAG's, with only the KG-specific instructions removed
  * diagnosis parsed with MedRAG's regex  \*\*Diagnosis\*\*:\s*(.*?)(?:\.|\n|$)
  * output CSV columns: Participant No., Generated Diagnosis, True Diagnosis, Generated report
Difference: MedRAG's public code embeds the *file paths* of training docs (bug);
we embed the file contents.

Resumable: each finished case is appended to <out>.jsonl; reruns skip them.

Usage:
  python3 experiments/medrag/milestone_before_fixes/run_baselines.py --mode llm
  python3 experiments/medrag/milestone_before_fixes/run_baselines.py --mode rag --doc-filter medrag
(defaults: --split data/final_split --outdir results/milestone --model gpt-6-luna --topk 1)
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EMBED_MODEL = "text-embedding-3-large"
DIAG_RE = re.compile(r"\*\*Diagnosis\*\*:\s*(.*?)(?:\.|\n|$)")

LABELS = ("acute copd exacerbation infection, bronchiectasis, bronchiolitis, bronchitis, bronchospasm acute "
          "asthma exacerbation, pulmonary embolism, pulmonary neoplasm, spontaneous pneumothorax, urti, viral "
          "pharyngitis, whooping cough, acute laryngitis, acute pulmonary edema, croup, larygospasm, epiglottitis, "
          "pneumonia, atrial fibrillation, myocarditis, pericarditis, psvt, possible nstemi stemi, stable angina, "
          "unstable angina, gerd, boerhaave syndrome, pancreatic neoplasm, scombroid food poisoning, inguinal hernia, "
          "tuberculosis, hiv initial infection, ebola, influenza, chagas, acute otitis media, acute rhinosinusitis, "
          "allergic sinusitis, chronic rhinosinusitis, myasthenia gravis, guillain barre syndrome, cluster headache, "
          "acute dystonic reactions, sle, sarcoidosis, anaphylaxis, panic attack, spontaneous rib fracture, anemia.")

# MedRAG's output format, kept verbatim so parsing/length conditions match.
OUTPUT_FORMAT = '''
    ### Diagnoses
    1. **Diagnosis**: Answer.
    2. **Explanations of diagnose**: Answer.

    ### Instructive question
    1. **Questions**: Answer.

    ### Pain/General Physiotherapist Treatments
    1. **Session No.: General Overview**
        - **Specific interventions/treatments**:
        - **Goals**:
        - **Exercises**:
        - **Manual Therapy**:
        - **Techniques**:

    2. **Exercise Recommendations from the Exercise List**:

    ### Pain Psychologist Treatments(if applicable)
    1. **Treatment 1**:

    ### Pain Medicine Treatments


    ### Recommendations for Further Evaluations
    1. **Evaluation 1**:
    '''

COMMON_TAIL = '''
        5. Ensure that the recommendations are evidence-based and consider the most recent and effective practices in pain management.
        6. The output should include four specific treatment-related fields:
           - "Diagnoses (related to pain)"
           - Explanations of diagnose
           - "Pain/General Physiotherapist Treatments\\nSession No.: General Overview\\n- Specific interventions/treatments"
           - "Pain Psychologist Treatments"
           - "Pain Medicine Treatments"
        7. In "Diagnoses", only output the diagnosis itself. Place all other explanations and analyses (if any) into "Explanations of diagnose".
        8. You can leave Psychologist Treatments blank if not applicable for the case, leaving text "Not applicable"
        9.If you think information is needed, guide the doctor to ask further questions which following areas to distinguish between the most likely diseases: Pain restriction; Location; Symptom. Seperate answers with ",". The output should only include aspects.
        10. The output should follow this structured format:
        '''


def system_prompt(mode):
    if mode == "rag":
        task1 = "1. Analyse and refer to the retrieved similar patients' cases which may be relevant to the diagnosis and assist with new patient cases."
    else:
        task1 = "1. Analyse the new patient case and assist with the diagnosis."
    return f'''
        You are a knowledgeable medical assistant with expertise in pain management.
        Your tasks are:
        {task1}
2. Output of "Diagnoses" must come from : {LABELS}
{COMMON_TAIL}
{OUTPUT_FORMAT}'''


def user_prompt(mode, query, retrieved):
    if mode == "rag":
        return f"{query}\nRetrieved Documents: {retrieved}\nNow complete the tasks in that format"
    return f"{query}\nNow complete the tasks in that format"


def load_api_key():
    if os.environ.get("OPENAI_API_KEY"):
        return
    env = os.path.join(ROOT, ".env")
    if os.path.exists(env):
        for line in open(env):
            if line.strip().startswith("OPENAI_API_KEY="):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"\'')
                return
    raise SystemExit("Set OPENAI_API_KEY in the environment or in 592Project/.env")


def with_retry(fn, tries=6):
    for t in range(tries):
        try:
            return fn()
        except Exception as e:  # rate limits / transient errors
            if t == tries - 1:
                raise
            wait = 2 ** t
            print(f"  retry in {wait}s: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(wait)


def embed(client, texts, batch=64):
    out = []
    for s in tqdm(range(0, len(texts), batch), desc="embedding"):
        r = with_retry(lambda: client.embeddings.create(model=EMBED_MODEL, input=texts[s:s + batch]))
        out.extend(d.embedding for d in r.data)
    return np.array(out, dtype=np.float32)


def cached_embeddings(client, texts, path):
    if os.path.exists(path):
        e = np.load(path)
        if len(e) == len(texts):
            return e
    e = embed(client, texts)
    np.save(path, e)
    return e


MEDRAG_DOC_KEYS = [  # same order as the teammate's main.py filter
    "Processed Diagnosis",
    "Case Text",
    "Pain Presentation and Description Areas of pain as per physiotherapy input",
    "Pain descriptions and assorted symptoms (self-report) Associated symptoms include: parasthesia, numbness, weakness, tingling, pins and needles",
    "Pain/General Physiotherapist Treatments (Treatments\nSession No.: General Overview\n- Specific interventions/treatments)",
    "Pain Psychologist Treatments (Treatments)",
    "Pain Medicine Treatments (Treatments)",
]


def filter_doc(d, mode):
    if mode == "medrag":
        return {k: d[k] for k in MEDRAG_DOC_KEYS if k in d}
    return {k: v for k, v in d.items() if not (k == "Diagnosis" and "Processed Diagnosis" in d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["llm", "rag"], required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--split", default=os.path.join(ROOT, "data", "final_split"))
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only first N test cases (smoke test)")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "milestone"))
    ap.add_argument("--doc-filter", choices=["full", "medrag"], default="full",
                    help="medrag: pass only the fields MedRAG main.py keeps for retrieved docs")
    args = ap.parse_args()

    load_api_key()
    client = OpenAI()
    os.makedirs(args.outdir, exist_ok=True)

    gt = pd.read_csv(os.path.join(args.split, "ground_truth.csv"))
    true_by_id = {int(r.PATIENT_ID): r.PATHOLOGY for r in gt.itertuples()}
    test_dir = os.path.join(args.split, "test")
    ids = sorted(true_by_id)[: args.limit] if args.limit else sorted(true_by_id)
    queries = {i: json.dumps(json.load(open(os.path.join(test_dir, f"participant_{i}.json")))) for i in ids}

    retrieved_by_id = {i: None for i in ids}
    retrieved_labels = {i: None for i in ids}
    if args.mode == "rag":
        train_dir = os.path.join(args.split, "train")
        names = sorted(os.listdir(train_dir), key=lambda n: int(re.findall(r"\d+", n)[0]))
        docs = [json.load(open(os.path.join(train_dir, n))) for n in names]
        for d in docs:  # unify label key (my split: "Diagnosis"; MedRAG-format split: "Processed Diagnosis")
            d.setdefault("Diagnosis", d.get("Processed Diagnosis"))
        doc_emb = cached_embeddings(client, [json.dumps({k: v for k, v in d.items() if k != "Diagnosis"}
                                                        if "Processed Diagnosis" in d else d) for d in docs],
                                    os.path.join(args.split, "emb_train.npy"))
        all_ids = sorted(true_by_id)
        q_emb_all = cached_embeddings(client, [json.dumps(json.load(open(os.path.join(
            test_dir, f"participant_{i}.json")))) for i in all_ids], os.path.join(args.split, "emb_test.npy"))
        q_emb = {i: q_emb_all[k] for k, i in enumerate(all_ids)}
        for i in ids:
            top = np.argsort(-(doc_emb @ q_emb[i]))[: args.topk]
            retrieved_by_id[i] = [filter_doc(docs[t], args.doc_filter) for t in top]
            retrieved_labels[i] = [docs[t]["Diagnosis"] for t in top]

    tag = f"{args.mode}_{args.model}" + (f"_top{args.topk}" if args.mode == "rag" else "")
    jsonl = os.path.join(args.outdir, f"{tag}.jsonl")
    done = {}
    if os.path.exists(jsonl):
        for line in open(jsonl):
            r = json.loads(line)
            done[r["Participant No."]] = r
    todo = [i for i in ids if i not in done]
    print(f"[{tag}] {len(done)} done, {len(todo)} to run")

    sysp = system_prompt(args.mode)
    lock = threading.Lock()

    def run(i):
        msgs = [{"role": "system", "content": sysp},
                {"role": "user", "content": user_prompt(args.mode, queries[i], retrieved_by_id[i])}]
        resp = with_retry(lambda: client.chat.completions.create(model=args.model, messages=msgs))
        report = resp.choices[0].message.content or ""
        m = DIAG_RE.findall(report)
        rec = {"Participant No.": i, "Generated Diagnosis": m[0] if m else "",
               "True Diagnosis": true_by_id[i], "Generated report": report,
               "Retrieved Diagnoses": retrieved_labels[i]}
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
    csv = os.path.join(args.outdir, f"{tag}.csv")
    pd.DataFrame(rows, columns=["Participant No.", "Generated Diagnosis", "True Diagnosis",
                                "Generated report", "Retrieved Diagnoses"]).to_csv(csv, index=False)
    print(f"wrote {csv} ({len(rows)}/{len(ids)} cases, "
          f"{sum(1 for r in rows if not r['Generated Diagnosis'])} unparsed)")


if __name__ == "__main__":
    main()
