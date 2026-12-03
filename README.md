# Warm-Prefix Rollback and Traceback-Only Escalation for Verifiable Long-Context Coding Agents

C.J. Bordeleau · Independent Researcher · December 2026

When can a small local model handle enough work to save large-tier resources without reducing verified task success? This paper tests warm-prefix reuse and selective handoff across local MLX and networked CUDA deployments. Each model keeps its own KV cache; no cache tensors are transferred between models.

[Read the paper (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Lean proof](lean/paper3/EscalationLadder.lean) · [Benchmark evidence](docs/evidence.md)

## Run it yourself

```sh
bash scripts/replay.sh
```

Start here to check the published evidence and recompute the tables without a GPU, model weights, or Docker. The [quickstart](docs/quickstart.md) also gives minimal commands to install and test MLX, build a fresh dense cache, and run a one-task live E2 smoke.

| Where | What to run |
| --- | --- |
| Linux or Docker on Mac/Linux | [Offline replay](docs/quickstart.md#1-verify-the-paper-and-results-no-models), no GPU or model weights |
| Native Apple Silicon macOS | [MLX tests and dense-cache bootstrap](docs/quickstart.md#2-install-and-test-the-mlx-runtime-no-model-downloads); Docker only for the Python verifier |
| Linux + NVIDIA CUDA, paired with the Mac | [Dedicated 8B server for the one-task E2 smoke](docs/quickstart.md#3-run-the-live-e2-reviewer-smoke) |

## What the experiments show

In E2 v2 (40 tasks, three seeds, four arms), traceback escalation solved 52/120 held-out trials versus 53/120 for direct 32B and 57/120 for direct 32B with repair. It used 52.7% less 32B active time than direct repair but was slower end to end (75.64 s vs. 29.00 s). No energy was measured. See the [v2 report](evidence/e2-v2/tables.md) and [timing and pairing receipt summary](evidence/e2-v2/manuscript-stats.json). Historical v1 results are retained separately.

## Repository map

| Path | Contents |
| --- | --- |
| [`paper/`](paper) | Manuscript, PDF, bibliography, and release checksums |
| [`lean/paper3/`](lean/paper3) | Lean 4 cost model, break-even theorems, and audit |
| [`experiments/paper3/`](experiments/paper3) | Experiment entry points |
| [`benchmarks/`](benchmarks), [`tests/`](tests) | Task fixtures, isolated verifier, and unit tests |
| [`runtime/`](runtime), [`kv_reanchor/`](kv_reanchor) | Escalation, telemetry, and rollback implementation |
| [`evidence/`](evidence) | Numeric benchmark projections and original digest provenance |
| [`docs/`](docs) | Benchmark map and reproduction notes |
| [`scripts/`](scripts) | Verification entry point |

## Build and verify

Install [Elan](https://lean-lang.org/install/). The pinned Lean 4.36.0 project does not require Mathlib.

From the repository root:

```sh
./scripts/verify.sh
```

This checks the distributed public file digests, builds Lean, and prints the checked theorem signatures and axiom lists. Use `--checksums-only` to verify the public files without Lean. The script does not run inference or regenerate outputs.

## Theorem map

[Checked signatures and axioms](lean/paper3/CHECK_OUTPUT.txt) give the exact rational cost model and its assumptions.

| Topic | Lean declarations |
| --- | --- |
| Small-first break-even with signed handoff overhead | `smallFirst_beats_largeOnly_iff`, `smallFirst_with_delta_beats_largeOnly_iff` |
| Boundary cases | `moe_active_param_trap`, `smallFirst_zero_solve_never_beats_largeOnly` |
| Prefill savings | `warmHandoff_savings` |
| Early abort and selective handoff | `earlyAbort_beats_fullSmall_iff`, `selectivePromotion_dominates` |

## Rebuild the paper

Run `bash paper/build.sh` from the repository root. See the [manuscript build notes](paper/README.md) for dependencies and what to expect from rebuilt PDF checksums.

## Related papers

[Paper 1](https://github.com/r4v3n-art/sat-feedback-movement) establishes movement-cost bounds for an abstract search model. The companion verified-search study studies what a single agent should accept after verifier feedback. Paper 3 tests which tier should execute a task and how to preserve the receiving tier's cache and useful evidence. Paper 3 uses a verifier as a routing signal; it does not claim systematic prevention of repeated single-agent failures as its own contribution.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) to cite the manuscript or code artifact.

The original code, scripts, and build configuration are licensed under [Apache 2.0](LICENSE). The manuscript source and PDF are licensed under [CC BY 4.0](paper/LICENSE.md). Third-party material remains under its own terms; these licenses do not grant permission to redistribute third-party content embedded in archived benchmark data or traces.

## v2 paired E2 protocol

The archived E2 tables are unchanged. The v2 harness adds a matched direct
32B repair control and an isolated hidden test suite that is never used to
route work or supply feedback. A direct repair gets one retry after a public
failure with the same maximum 300-token normalized public traceback used by
the hybrid. The warm raw arm sends the local draft and public failure log.
Across arms, each public pass is based on six checks; the selected final
answer is then graded against ten separate hidden checks. These held-out
checks are public to reviewers; the harness keeps them out of all prompts,
gates, and candidate selection.

    scratch="$(mktemp -d)"
    python3 -m experiments.paper3.exp_e2_8b_to_32b_runtime --smoke --seeds 1 --output "$scratch/smoke.jsonl"

The command produces eight clearly marked **synthetic** routing rows for two
tasks and seed 42. It uses no GPU, Docker, or model calls, and the rows are not
benchmark evidence. Add `--real-verifier` to that command (with a new output
path) to execute both suites on the scripted candidates in offline Docker.
Set `PAPER3_VALIDATE_REFERENCES=1` when running
`python -m pytest tests/test_e2_hidden_fixtures.py` to verify all 240 public and
400 held-out cases against their references. Both require the verifier image
and Python dependencies in the [quickstart](docs/quickstart.md). In an MLX-only
environment the optional PyTorch RoPE tests skip; the archived C/D fold tests
skip only when their original receipts are absent.

The live path requires the dedicated 8B endpoint, pinned reviewer dense cache
and network-isolated verifier from the quickstart. Use a new, private state
directory outside the checkout, with an existing parent:

```sh
python -u -m experiments.paper3.exp_e2_8b_to_32b_runtime \
  --live --real-verifier --seeds 3 --reviewer-cache "$cache" \
  --dense-snapshot "$dense_snapshot" --small-url "$small_url" \
  --small-build "$small_build_and_model_provenance" --dedicated-small-endpoint \
  --state-dir "$private_run" --output evidence/e2_v2_3seed.jsonl
```

It runs serially (`concurrency=1`), with seeds 42, 43 and 44, temperature 0.2,
and 1,024 generation tokens per call. Keep unrelated inference off both
machines while measuring latency. The runner durably checkpoints each
completed inference and public check in a private journal, then freezes all
final candidates before hidden grading. It flushes each final numeric JSONL
receipt. Use the same arguments plus `--resume` after an interruption; never
share the journal or any intermediate code. The timing records exclude
post-hoc grading; `timing_resumed` identifies wall times reconstructed across
process restarts (excluding downtime). API-equivalent costs are not charges.
See the [analysis guide](analysis/README.md) for paired tests, task-cluster
intervals, and PDF/PNG figures. The dry smoke is not live benchmark evidence.

The [v2 numeric E3 replay projection](evidence/other-comparisons.json)
fills a missing public evidence projection without rerunning inference:
schema-only checks accepted three wrong answers at each recorded load
level; schema plus source checks accepted none on these fixtures. It is
not evidence of general production extraction accuracy.
