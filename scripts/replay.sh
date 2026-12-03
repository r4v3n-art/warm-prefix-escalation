#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/verify.sh --checksums-only
python3 paper/generate_tables.py --check

# The v2 tables are supplementary: do not rewrite the historical paper tables.
if [[ -f evidence/e2_v2_3seed.jsonl ]]; then
  scratch=$(mktemp -d)
  trap 'rm -rf "$scratch"' EXIT
  python3 -B -m analysis.e2_v2 evidence/e2_v2_3seed.jsonl --output "$scratch/stats.json"
  cmp "$scratch/stats.json" evidence/e2-v2/stats.json
  python3 -B scripts/generate_tables.py "$scratch/stats.json" --output "$scratch/tables.md"
  cmp "$scratch/tables.md" evidence/e2-v2/tables.md
  python3 -B -m analysis.e2_v2_final_tables evidence/e2_v2_3seed.jsonl "$scratch/stats.json" \
    --out evidence/e2-v2 --tables paper/tables --check
  if [[ -f evidence/e2-v2/stage-receipts.jsonl ]]; then
    python3 -B -m analysis.e2_v2_manuscript --check
  fi
  printf 'E2 v2 statistics, Markdown, and supplementary LaTeX regenerate exactly.\n'
fi
