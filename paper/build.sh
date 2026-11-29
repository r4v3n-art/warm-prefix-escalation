#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 generate_tables.py
if grep -nE '\[INSERT|TODO|TBD' main.tex; then exit 1; fi
if command -v tectonic >/dev/null 2>&1; then
  tectonic -X compile --keep-logs --keep-intermediates main.tex
elif command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
else
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  bibtex main
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
fi
if grep -nE '^(!|Overfull|Underfull|LaTeX Warning: (Citation|Reference)|LaTeX Warning: There were undefined|Package .* Warning:)' main.log; then exit 1; fi
if command -v pdftotext >/dev/null 2>&1; then
  t=$(mktemp); trap 'rm -f "$t"' EXIT
  pdftotext main.pdf "$t"
  if grep -nF '??' "$t"; then exit 1; fi
fi
test -s main.pdf
