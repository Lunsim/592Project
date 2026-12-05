"""Rebuild the teammate's MedRAG-format dataset with corrected case text.

Same 551 test / 1000 train cases and same file layout; only the text fields change.
Her adapter wrote binary evidences as bare questions ("Do you have a hiatal hernia?"),
so the model could not tell which findings were present. Here every present evidence
gets an explicit answer, multi-valued answers are grouped, and symptoms are separated
from medical history / risk factors.

Input : data/original_split   (the teammate's dataset.zip)
Output: data/final_split/dataset/{df/train, df/test, AI Data Set with Categories.csv,
                                  knowledge graph of DDXPlus.xlsx}
        data/final_split/{test, train} -> symlinks, ground_truth.csv  (for run_baselines.py)
        data/final_split/Embeddings_saved -> KG symptom-embedding cache (KG nodes unchanged)
"""
import json
import os
import shutil
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "original_split")
OUT = os.path.join(ROOT, "data", "final_split")
DS = os.path.join(OUT, "dataset")
EV = json.load(open(os.path.join(ROOT, "data", "ddxplus", "release_evidences.json")))
sys.path.insert(0, os.path.join(ROOT, "src"))
from labels import canonical  # noqa: E402

TEXT_FIELDS = [
    "Case Text",
    "Pain Presentation and Description",
    "Pain Presentation and Description Areas of pain as per physiotherapy input",
    "Pain descriptions and assorted symptoms (self-report)",
    "Pain descriptions and assorted symptoms (self-report) Associated symptoms include: parasthesia, numbness, weakness, tingling, pins and needles",
    "Pain restriction",
]


def fixed_text(age, sex, initial, codes):
    symptoms, history = {}, {}
    for code in codes:
        q, _, val = code.partition("_@_")
        info = EV[q]
        if val:
            m = info.get("value_meaning", {}).get(val)
            ans = m["en"] if m else str(val)
        else:
            ans = "Yes"
        (history if info["is_antecedent"] else symptoms).setdefault(info["question_en"].strip(), []).append(ans)
    fmt = lambda d: " ".join(f"{q} {', '.join(a)}." for q, a in d.items())
    sex_word = "female" if sex == "F" else "male"
    return (f"The patient is {age} years old and {sex_word}. "
            f"Chief complaint: {EV[initial]['question_en'].strip()} "
            f"Symptoms: {fmt(symptoms)} "
            f"Medical history and risk factors: {fmt(history)}").strip()


def main():
    os.makedirs(os.path.join(DS, "df"), exist_ok=True)
    new_text = {}
    for split in ("train", "test"):
        src_dir, dst_dir = os.path.join(SRC, "df", split), os.path.join(DS, "df", split)
        os.makedirs(dst_dir, exist_ok=True)
        for name in os.listdir(src_dir):
            if not name.endswith(".json"):
                continue
            case = json.load(open(os.path.join(src_dir, name)))
            text = fixed_text(case["Age"], case["Sex"], case["Initial Evidence"], case["Evidences"])
            for f in TEXT_FIELDS:
                if f in case:
                    case[f] = text
            new_text[str(case["Participant No."])] = text
            with open(os.path.join(dst_dir, name), "w") as fh:
                json.dump(case, fh, ensure_ascii=False, indent=2)

    meta = pd.read_csv(os.path.join(SRC, "AI Data Set with Categories.csv"))
    ids = meta["Participant No."].astype(str)
    for f in TEXT_FIELDS:
        if f in meta.columns:
            meta[f] = ids.map(new_text)
    assert meta["Case Text"].notna().all()
    meta.to_csv(os.path.join(DS, "AI Data Set with Categories.csv"), index=False)
    shutil.copy(os.path.join(SRC, "knowledge graph of DDXPlus.xlsx"), DS)

    kg_cache = os.path.join(ROOT, "teammate", "Final_project", "MedRAG", "Embeddings_saved", "CP_KG_embeddings")
    os.makedirs(os.path.join(OUT, "Embeddings_saved"), exist_ok=True)
    shutil.copytree(kg_cache, os.path.join(OUT, "Embeddings_saved", "CP_KG_embeddings"), dirs_exist_ok=True)

    for split in ("train", "test"):
        link = os.path.join(OUT, split)
        if not os.path.islink(link):
            os.symlink(os.path.join("dataset", "df", split), link)
    te = meta[~ids.str.startswith("train")]
    pd.DataFrame({
        "PATIENT_ID": te["Participant No."].astype(int),
        "Filtered_Diagnoses": [str([canonical(x)]) for x in te["Processed Diagnosis"]],
        "PATHOLOGY": te["Processed Diagnosis"],
    }).sort_values("PATIENT_ID").to_csv(os.path.join(OUT, "ground_truth.csv"), index=False)
    print(f"wrote {len(new_text)} cases to {OUT}")


if __name__ == "__main__":
    main()
