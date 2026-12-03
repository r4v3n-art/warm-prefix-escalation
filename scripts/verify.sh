#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  ""|--checksums-only) ;;
  *) printf 'Usage: %s [--checksums-only]\n' "$0" >&2; exit 2 ;;
esac
if command -v sha256sum >/dev/null 2>&1; then
  checksum=(sha256sum -c)
else
  checksum=(shasum -a 256 -c)
fi
"${checksum[@]}" ARTIFACTS.sha256
"${checksum[@]}" paper/SHA256SUMS
if [[ "${1:-}" != --checksums-only ]]; then
  cd lean/paper3
  lake build
  lake env lean CheckSignatures.lean
  if [[ -f E2V2Budgets.lean ]]; then lake env lean E2V2Budgets.lean; fi
fi
