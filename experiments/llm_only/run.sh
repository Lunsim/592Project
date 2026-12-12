#!/usr/bin/env bash
# LLM-only: the patient's case text, no retrieved evidence. One GPT-6 Luna call per patient.
# Output: results/{dev,balanced}/llm_fixed/   (dev = natural split). Cached runs make no API calls.
set -euo pipefail
cd "$(dirname "$0")/../.."
run() { python3 src/run.py --prompt fixed "$@"; }   # add --dry-run to check prompts / cache misses

run --split dev      --system llm
run --split balanced --system llm
