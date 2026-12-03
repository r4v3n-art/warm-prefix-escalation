# Experiment E2 v2

Pooled task/seed counts are descriptive. Wilson intervals are at task level (within each seed and across seeds using task-majority solves). Exact two-sided McNemar tests match the same tasks between arms; nominal p-values are not multiplicity-adjusted. The primary scope with three seeds is task majority; per-seed results are sensitivity checks.

Pooled solve-rate, work and figure intervals are 95% percentile bootstrap intervals (10,000 draws, resampling tasks while retaining all seed observations for each selected task). API-equivalent cost is not measured expenditure.

## Concurrency 1: 40 tasks × 3 seed(s)

### Pooled outcomes and mean per seed

| Arm | Public pooled [cluster 95% CI] | Public mean per seed | Hidden pooled [cluster 95% CI] | Hidden mean per seed |
| --- | --- | --- | --- | --- |
| direct_32b | 51/120 (42.5%) [28.3%, 56.7%] | 17.00/40 | 53/120 (44.2%) [30.0%, 58.3%] | 17.67/40 |
| direct_32b_repair | 60/120 (50.0%) [35.0%, 65.0%] | 20.00/40 | 57/120 (47.5%) [32.5%, 62.5%] | 19.00/40 |
| hybrid_traceback | 58/120 (48.3%) [33.3%, 62.5%] | 19.33/40 | 52/120 (43.3%) [29.2%, 57.5%] | 17.33/40 |
| warm_raw | 61/120 (50.8%) [36.7%, 65.0%] | 20.33/40 | 59/120 (49.2%) [35.0%, 63.3%] | 19.67/40 |

### Mean work per trial [cluster 95% CI]

| Arm | Wall s | 8B active s | 32B active s | API-equivalent USD |
| --- | --- | --- | --- | --- |
| direct_32b | 16.348 [13.270, 19.708] | 0.000 [0.000, 0.000] | 15.798 [12.710, 19.157] | 0.001802 [0.001621, 0.002001] |
| direct_32b_repair | 29.002 [22.377, 35.966] | 0.000 [0.000, 0.000] | 28.036 [21.515, 34.921] | 0.003056 [0.002560, 0.003559] |
| hybrid_traceback | 75.637 [58.515, 94.710] | 61.463 [47.689, 77.014] | 13.274 [9.482, 17.292] | 0.001374 [0.001022, 0.001725] |
| warm_raw | 76.488 [58.578, 96.677] | 59.633 [46.068, 75.187] | 15.860 [11.189, 20.835] | 0.001751 [0.001283, 0.002233] |

### Solve rate and Wilson 95% interval

| Arm | Scope | Public solves | Hidden solves |
| --- | --- | --- | --- |
| direct_32b | seed:42 | 17/40 (42.5%) [28.5%, 57.8%] | 19/40 (47.5%) [32.9%, 62.5%] |
| direct_32b | seed:43 | 18/40 (45.0%) [30.7%, 60.2%] | 18/40 (45.0%) [30.7%, 60.2%] |
| direct_32b | seed:44 | 16/40 (40.0%) [26.3%, 55.4%] | 16/40 (40.0%) [26.3%, 55.4%] |
| direct_32b | task_majority | 17/40 (42.5%) [28.5%, 57.8%] | 19/40 (47.5%) [32.9%, 62.5%] |
| direct_32b_repair | seed:42 | 20/40 (50.0%) [35.2%, 64.8%] | 18/40 (45.0%) [30.7%, 60.2%] |
| direct_32b_repair | seed:43 | 20/40 (50.0%) [35.2%, 64.8%] | 20/40 (50.0%) [35.2%, 64.8%] |
| direct_32b_repair | seed:44 | 20/40 (50.0%) [35.2%, 64.8%] | 19/40 (47.5%) [32.9%, 62.5%] |
| direct_32b_repair | task_majority | 20/40 (50.0%) [35.2%, 64.8%] | 20/40 (50.0%) [35.2%, 64.8%] |
| hybrid_traceback | seed:42 | 20/40 (50.0%) [35.2%, 64.8%] | 18/40 (45.0%) [30.7%, 60.2%] |
| hybrid_traceback | seed:43 | 20/40 (50.0%) [35.2%, 64.8%] | 19/40 (47.5%) [32.9%, 62.5%] |
| hybrid_traceback | seed:44 | 18/40 (45.0%) [30.7%, 60.2%] | 15/40 (37.5%) [24.2%, 53.0%] |
| hybrid_traceback | task_majority | 19/40 (47.5%) [32.9%, 62.5%] | 17/40 (42.5%) [28.5%, 57.8%] |
| warm_raw | seed:42 | 20/40 (50.0%) [35.2%, 64.8%] | 20/40 (50.0%) [35.2%, 64.8%] |
| warm_raw | seed:43 | 20/40 (50.0%) [35.2%, 64.8%] | 19/40 (47.5%) [32.9%, 62.5%] |
| warm_raw | seed:44 | 21/40 (52.5%) [37.5%, 67.1%] | 20/40 (50.0%) [35.2%, 64.8%] |
| warm_raw | task_majority | 21/40 (52.5%) [37.5%, 67.1%] | 20/40 (50.0%) [35.2%, 64.8%] |

### Local false accepts

Denominator: trials accepted at the 8B tier. A false accept failed at least one hidden test.

| Arm | False accepted / locally kept (descriptive) |
| --- | --- |
| hybrid_traceback | 5/44 (11.4%) |
| warm_raw | 6/46 (13.0%) |

| Arm | Seed | False accepted / locally kept (Wilson 95%) |
| --- | --- | --- |
| hybrid_traceback | 42 | 1/14 (7.1%) [1.3%, 31.5%] |
| hybrid_traceback | 43 | 2/14 (14.3%) [4.0%, 39.9%] |
| hybrid_traceback | 44 | 2/16 (12.5%) [3.5%, 36.0%] |
| warm_raw | 42 | 2/16 (12.5%) [3.5%, 36.0%] |
| warm_raw | 43 | 2/14 (14.3%) [4.0%, 39.9%] |
| warm_raw | 44 | 2/16 (12.5%) [3.5%, 36.0%] |

### Exact paired McNemar tests

Primary pairing: `task_majority`. Positive delta favors arm B.

| Scope | Outcome | A | B | N | Both | A only | B only | Neither | B−A | Exact p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed:42 | public | direct_32b | direct_32b_repair | 40 | 17 | 0 | 3 | 20 | +7.5% | 0.25 |
| seed:42 | hidden | direct_32b | direct_32b_repair | 40 | 17 | 2 | 1 | 20 | -2.5% | 1 |
| seed:42 | public | direct_32b | hybrid_traceback | 40 | 17 | 0 | 3 | 20 | +7.5% | 0.25 |
| seed:42 | hidden | direct_32b | hybrid_traceback | 40 | 18 | 1 | 0 | 21 | -2.5% | 1 |
| seed:42 | public | direct_32b | warm_raw | 40 | 15 | 2 | 5 | 18 | +7.5% | 0.453125 |
| seed:42 | hidden | direct_32b | warm_raw | 40 | 16 | 3 | 4 | 17 | +2.5% | 1 |
| seed:42 | public | direct_32b_repair | hybrid_traceback | 40 | 19 | 1 | 1 | 19 | +0.0% | 1 |
| seed:42 | hidden | direct_32b_repair | hybrid_traceback | 40 | 17 | 1 | 1 | 21 | +0.0% | 1 |
| seed:42 | public | direct_32b_repair | warm_raw | 40 | 17 | 3 | 3 | 17 | +0.0% | 1 |
| seed:42 | hidden | direct_32b_repair | warm_raw | 40 | 17 | 1 | 3 | 19 | +5.0% | 0.625 |
| seed:42 | public | hybrid_traceback | warm_raw | 40 | 17 | 3 | 3 | 17 | +0.0% | 1 |
| seed:42 | hidden | hybrid_traceback | warm_raw | 40 | 16 | 2 | 4 | 18 | +5.0% | 0.6875 |
| seed:43 | public | direct_32b | direct_32b_repair | 40 | 18 | 0 | 2 | 20 | +5.0% | 0.5 |
| seed:43 | hidden | direct_32b | direct_32b_repair | 40 | 17 | 1 | 3 | 19 | +5.0% | 0.625 |
| seed:43 | public | direct_32b | hybrid_traceback | 40 | 17 | 1 | 3 | 19 | +5.0% | 0.625 |
| seed:43 | hidden | direct_32b | hybrid_traceback | 40 | 17 | 1 | 2 | 20 | +2.5% | 1 |
| seed:43 | public | direct_32b | warm_raw | 40 | 16 | 2 | 4 | 18 | +5.0% | 0.6875 |
| seed:43 | hidden | direct_32b | warm_raw | 40 | 15 | 3 | 4 | 18 | +2.5% | 1 |
| seed:43 | public | direct_32b_repair | hybrid_traceback | 40 | 18 | 2 | 2 | 18 | +0.0% | 1 |
| seed:43 | hidden | direct_32b_repair | hybrid_traceback | 40 | 17 | 3 | 2 | 18 | -2.5% | 1 |
| seed:43 | public | direct_32b_repair | warm_raw | 40 | 16 | 4 | 4 | 16 | +0.0% | 1 |
| seed:43 | hidden | direct_32b_repair | warm_raw | 40 | 17 | 3 | 2 | 18 | -2.5% | 1 |
| seed:43 | public | hybrid_traceback | warm_raw | 40 | 17 | 3 | 3 | 17 | +0.0% | 1 |
| seed:43 | hidden | hybrid_traceback | warm_raw | 40 | 16 | 3 | 3 | 18 | +0.0% | 1 |
| seed:44 | public | direct_32b | direct_32b_repair | 40 | 16 | 0 | 4 | 20 | +10.0% | 0.125 |
| seed:44 | hidden | direct_32b | direct_32b_repair | 40 | 16 | 0 | 3 | 21 | +7.5% | 0.25 |
| seed:44 | public | direct_32b | hybrid_traceback | 40 | 14 | 2 | 4 | 20 | +5.0% | 0.6875 |
| seed:44 | hidden | direct_32b | hybrid_traceback | 40 | 13 | 3 | 2 | 22 | -2.5% | 1 |
| seed:44 | public | direct_32b | warm_raw | 40 | 14 | 2 | 7 | 17 | +12.5% | 0.179688 |
| seed:44 | hidden | direct_32b | warm_raw | 40 | 14 | 2 | 6 | 18 | +10.0% | 0.289062 |
| seed:44 | public | direct_32b_repair | hybrid_traceback | 40 | 16 | 4 | 2 | 18 | -5.0% | 0.6875 |
| seed:44 | hidden | direct_32b_repair | hybrid_traceback | 40 | 14 | 5 | 1 | 20 | -10.0% | 0.21875 |
| seed:44 | public | direct_32b_repair | warm_raw | 40 | 16 | 4 | 5 | 15 | +2.5% | 1 |
| seed:44 | hidden | direct_32b_repair | warm_raw | 40 | 16 | 3 | 4 | 17 | +2.5% | 1 |
| seed:44 | public | hybrid_traceback | warm_raw | 40 | 16 | 2 | 5 | 17 | +7.5% | 0.453125 |
| seed:44 | hidden | hybrid_traceback | warm_raw | 40 | 15 | 0 | 5 | 20 | +12.5% | 0.0625 |
| task_majority | public | direct_32b | direct_32b_repair | 40 | 17 | 0 | 3 | 20 | +7.5% | 0.25 |
| task_majority | hidden | direct_32b | direct_32b_repair | 40 | 18 | 1 | 2 | 19 | +2.5% | 1 |
| task_majority | public | direct_32b | hybrid_traceback | 40 | 17 | 0 | 2 | 21 | +5.0% | 0.5 |
| task_majority | hidden | direct_32b | hybrid_traceback | 40 | 17 | 2 | 0 | 21 | -5.0% | 0.5 |
| task_majority | public | direct_32b | warm_raw | 40 | 16 | 1 | 5 | 18 | +10.0% | 0.21875 |
| task_majority | hidden | direct_32b | warm_raw | 40 | 16 | 3 | 4 | 17 | +2.5% | 1 |
| task_majority | public | direct_32b_repair | hybrid_traceback | 40 | 18 | 2 | 1 | 19 | -2.5% | 1 |
| task_majority | hidden | direct_32b_repair | hybrid_traceback | 40 | 16 | 4 | 1 | 19 | -7.5% | 0.375 |
| task_majority | public | direct_32b_repair | warm_raw | 40 | 17 | 3 | 4 | 16 | +2.5% | 1 |
| task_majority | hidden | direct_32b_repair | warm_raw | 40 | 17 | 3 | 3 | 17 | +0.0% | 1 |
| task_majority | public | hybrid_traceback | warm_raw | 40 | 17 | 2 | 4 | 17 | +5.0% | 0.6875 |
| task_majority | hidden | hybrid_traceback | warm_raw | 40 | 16 | 1 | 4 | 19 | +7.5% | 0.375 |
