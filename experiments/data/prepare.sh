#!/usr/bin/env bash
# Build the two DDXPlus splits used in the paper (no API calls).
#   natural  (data/final_split):    551 test patients, DDXPlus label distribution, pool of 1,000
#   balanced (data/balanced_split): 343 test patients = 49 diseases x 7, pool of 1,000, seed 42
# Both splits are already in the repository; run this only to rebuild them.
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 experiments/data/fix_case_text.py
# needs the raw DDXPlus release (https://figshare.com/articles/dataset/22687585):
# python3 experiments/data/build_balanced_split.py --raw <dir with release_test_patients, release_train_patients>
