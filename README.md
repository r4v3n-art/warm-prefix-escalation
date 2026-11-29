# Warm-Prefix Rollback and Traceback-Only Escalation for Verifiable Long-Context Coding Agents

Christopher J. Bordeleau · Independent Researcher · November 2026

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

In the 40-task CUDA 8B to MLX 32B experiment, hybrid routing retained all direct 32B solves and made 26 instead of 40 dense calls. It reduced expensive-tier use, but p95 latency was higher than direct 32B. The reported costs are API-equivalent estimates, not bills from a cloud provider.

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
