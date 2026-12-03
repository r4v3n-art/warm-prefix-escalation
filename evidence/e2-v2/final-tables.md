# E2 v2 final tables

E2 v2 uses the four frozen arms; no standalone small-only arm was run. Pooled Wilson intervals are descriptive because seeds share tasks. Use the task-cluster bootstrap and task-majority McNemar tests for inference; nominal p-values are not multiplicity-adjusted. Seed SD is descriptive. Cache shares are cached prompt tokens divided by prompt tokens, not request hit rates. No whole-system energy was recorded. The ladder is paired active seconds: small plus added minus avoided, with a separate measured wall gap. Avoided cost conditions on local keeps and added cost on escalations; unconditional direct latency cannot be substituted into both terms.

## Solves

| Arm | Public solves [Wilson] | Held-out solves [Wilson] | Held-out seed SD |
| --- | --- | --- | --- |
| direct_32b | 51/120 (42.5%) [34.0%, 51.4%] | 53/120 (44.2%) [35.6%, 53.1%] | 3.8% |
| direct_32b_repair | 60/120 (50.0%) [41.2%, 58.8%] | 57/120 (47.5%) [38.8%, 56.4%] | 2.5% |
| hybrid_traceback | 58/120 (48.3%) [39.6%, 57.2%] | 52/120 (43.3%) [34.8%, 52.3%] | 5.2% |
| warm_raw | 61/120 (50.8%) [42.0%, 59.6%] | 59/120 (49.2%) [40.4%, 58.0%] | 1.4% |

## Work

| Arm | Wall s | P95 wall s | 8B active s | 32B active s | 8B cached | 32B cached | Prompt tokens | Output tokens | J / solve |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct_32b | 16.348 | 35.383 | 0.000 | 15.798 | n/a | 98.5% | 8298 | 288 | n/a |
| direct_32b_repair | 29.002 | 75.637 | 0.000 | 28.036 | n/a | 97.8% | 13166 | 493 | n/a |
| hybrid_traceback | 75.637 | 185.973 | 61.463 | 13.274 | 99.7% | 97.5% | 13609 | 528 | n/a |
| warm_raw | 76.488 | 211.365 | 59.633 | 15.860 | 99.9% | 90.6% | 13862 | 527 | n/a |

## Paired

| Arm A | Arm B | Outcome | A only | B only | B-A | Exact p |
| --- | --- | --- | --- | --- | --- | --- |
| direct_32b | direct_32b_repair | public | 0 | 3 | 7.5% | 0.25 |
| direct_32b | direct_32b_repair | hidden | 1 | 2 | 2.5% | 1 |
| direct_32b | hybrid_traceback | public | 0 | 2 | 5.0% | 0.5 |
| direct_32b | hybrid_traceback | hidden | 2 | 0 | -5.0% | 0.5 |
| direct_32b | warm_raw | public | 1 | 5 | 10.0% | 0.21875 |
| direct_32b | warm_raw | hidden | 3 | 4 | 2.5% | 1 |
| direct_32b_repair | hybrid_traceback | public | 2 | 1 | -2.5% | 1 |
| direct_32b_repair | hybrid_traceback | hidden | 4 | 1 | -7.5% | 0.375 |
| direct_32b_repair | warm_raw | public | 3 | 4 | 2.5% | 1 |
| direct_32b_repair | warm_raw | hidden | 3 | 3 | 0.0% | 1 |
| hybrid_traceback | warm_raw | public | 2 | 4 | 5.0% | 0.6875 |
| hybrid_traceback | warm_raw | hidden | 1 | 4 | 7.5% | 0.375 |

## Ladder

| Arm | p1 | Small s | Added s | Avoided s | Active gap s | Wall gap s |
| --- | --- | --- | --- | --- | --- | --- |
| hybrid_traceback | 36.7% | +61.463 | +0.250 | +2.773 | +58.939 | +59.289 |
| warm_raw | 38.3% | +59.633 | +3.109 | +3.047 | +59.695 | +60.140 |

Receipts SHA-256: `c221a1fbb25a0b43e78acd221f2f9a11fb182ce516efa088299fe9895bba7bb8`.

Stats SHA-256: `c7458f213bf9b827bfdf13e0c9161d943bfe9ef0a5ff9533e728c3b316ae92db`.
