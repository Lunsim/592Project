"""Build the class-balanced held-out split (MedRAG paper recipe, scaled down), in the same
MedRAG file format as the dev split so every runner treats both identically.

Recipe (MedRAG App. B.1, seed 42): class-balanced test cases from the official DDXPlus test
split and a class-balanced retrieval pool from the official train split.
  test : 7 cases x 49 diseases = 343      (Localized edema included, see FINDINGS.md)
  train: 1000 cases, 20 or 21 per disease
Case text uses the same rendering as the dev split (experiments/data/fix_case_text.fixed_text).

Usage:
  python3 experiments/data/build_balanced_split.py --raw <dir with release_test_patients, release_train_patients>
  (download: https://figshare.com/articles/dataset/22687585 ; the raw files are not kept)
Output: data/balanced_split/{test, train, ground_truth.csv}
"""
import argparse
import ast
import json
import os

import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fix_case_text import TEXT_FIELDS, fixed_text  # noqa: E402
from labels import canonical  # noqa: E402
SEED, N_TEST_PER_CLASS, N_TRAIN = 42, 7, 1000
TREATMENT_FIELDS = [
    "Pain/General Physiotherapist Treatments (Treatments\nSession No.: General Overview\n- Specific interventions/treatments)",
    "Pain Psychologist Treatments (Treatments)",
    "Pain Medicine Treatments (Treatments)",
]


def to_case(pid, row):
    """One patient in the dev split's MedRAG format (no label)."""
    codes = ast.literal_eval(row["EVIDENCES"])
    text = fixed_text(int(row["AGE"]), row["SEX"], row["INITIAL_EVIDENCE"], codes)
    return {"Participant No.": str(pid), "Age": int(row["AGE"]), "Sex": row["SEX"],
            "Initial Evidence": row["INITIAL_EVIDENCE"], "Evidences": codes,
            **{f: text for f in TEXT_FIELDS}, **{f: "" for f in TREATMENT_FIELDS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "balanced_split"))
    a = ap.parse_args()
    cols = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE"]
    te = pd.read_csv(os.path.join(a.raw, "release_test_patients"), usecols=cols)
    tr = pd.read_csv(os.path.join(a.raw, "release_train_patients"), usecols=cols)
    te["src_row"], tr["src_row"] = te.index, tr.index
    classes = sorted(te.PATHOLOGY.unique())
    assert len(classes) == 49, len(classes)

    rng = np.random.RandomState(SEED)
    test = pd.concat([te[te.PATHOLOGY == c].sample(N_TEST_PER_CLASS, random_state=rng) for c in classes])
    test = test.sample(frac=1, random_state=rng).reset_index(drop=True)
    base, extra = divmod(N_TRAIN, len(classes))
    more = set(rng.choice(classes, extra, replace=False))
    train = pd.concat([tr[tr.PATHOLOGY == c].sample(base + (c in more), random_state=rng) for c in classes])
    train = train.sample(frac=1, random_state=rng).reset_index(drop=True)

    for d in ("test", "train"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    gt = []
    for i, row in enumerate(test.to_dict("records"), start=1):
        json.dump(to_case(i, row), open(os.path.join(a.out, "test", f"participant_{i}.json"), "w"), indent=2)
        gt.append({"PATIENT_ID": i, "Filtered_Diagnoses": str([canonical(row["PATHOLOGY"])]),
                   "PATHOLOGY": row["PATHOLOGY"], "src_row": row["src_row"]})
    pd.DataFrame(gt).to_csv(os.path.join(a.out, "ground_truth.csv"), index=False)
    for j, row in enumerate(train.to_dict("records"), start=1):
        case = {**to_case(f"train_{j}", row), "Processed Diagnosis": row["PATHOLOGY"]}
        json.dump(case, open(os.path.join(a.out, "train", f"participant_train_{j}.json"), "w"), indent=2)
    print(f"test {len(test)} ({test.PATHOLOGY.nunique()} diseases x {N_TEST_PER_CLASS}); "
          f"train {len(train)} ({train.PATHOLOGY.value_counts().min()}-{train.PATHOLOGY.value_counts().max()} per disease)")


if __name__ == "__main__":
    main()
