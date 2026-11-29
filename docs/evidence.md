# Evidence and reproduction

Run `bash scripts/replay.sh` to verify this release and reconstruct the manuscript comparison tables without a GPU, model weights, or inference. The [quickstart](quickstart.md) documents a separate optional live E2 reviewer smoke. The smoke is not a fresh run of the complete study.

| Public input | What is included |
|---|---|
| [E2](../evidence/e2.json) | Numeric measurements and task/arm labels for the 8B-to-32B routing comparison |
| [E3](../evidence/e3.json) | Numeric measurements and task/arm labels for the mixed-workload comparison |
| [C2 16k](../evidence/c2-16k.json), [C2 32k](../evidence/c2-32k.json) | Numeric summaries for the separate rollback microbenchmark table |
| [Additional comparisons](../evidence/other-comparisons.json) | Selected numeric evidence from supporting experiments; not a complete reconstruction of the original trace archives |
| [Original SHA-256 digests](../evidence/archive-digests.json) | Provenance for the manuscript digest table; original archival files are not distributed here |

Only identifiers used to group tasks or experimental arms, numeric results, and digests are distributed in the evidence data. These projections omit generated solutions, model messages, verifier text, raw prompts, transcripts, cache tensors, and operational metadata. This does not remove the benchmark's hand-authored public fixtures from the code release. `ARTIFACTS.sha256` and `paper/SHA256SUMS` authenticate the public files, not the original archives.

The checked [Lean source](../lean/paper3/EscalationLadder.lean) uses Lean 4.36.0 and does not require Mathlib. The experiment implementations are included for inspection; older archived-mode entry points depend on original receipts and are not standalone from this release. The supported fresh-run workflow is the reviewer smoke in the quickstart.
