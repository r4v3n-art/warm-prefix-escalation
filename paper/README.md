# Paper 3 manuscript

- [PDF](main.pdf) and [LaTeX source](main.tex)
- [Release hashes for the manuscript, Lean source, and numeric evidence](SHA256SUMS)
- [Evidence-path index](evidence-paths.txt)
- [Exact Lean signatures](../lean/paper3/CHECK_OUTPUT.txt)

Built with Tectonic 0.17.0 and BibTeX. To rebuild, run bash paper/build.sh from the repository root. To verify the published bytes (before a rebuild changes PDF metadata), run shasum -a 256 -c paper/SHA256SUMS. The table generator reads the public numeric projections without running inference. Original raw-evidence hashes are provenance only and are not locally verifiable without the private archives.

The E2 v2 tables and rational latency witnesses replay from the frozen trial data and the sanitized timing projection. Run `bash scripts/replay.sh` from the repository root; `bash scripts/verify.sh` also checks the Lean module and the v2 witnesses. Historical numeric projections remain in the repository as provenance.
