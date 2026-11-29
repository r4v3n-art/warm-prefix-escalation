#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/verify.sh --checksums-only
python3 paper/generate_tables.py --check
