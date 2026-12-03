# E2 v2 analysis

From the repository root, after a live benchmark:

```sh
python -m analysis.e2_v2 trials.jsonl --output build/e2-v2/stats.json
python -m pip install -r analysis/requirements.txt  # Optional: figures only
python scripts/generate_tables.py build/e2-v2/stats.json \
  --output build/e2-v2/tables.md --figures build/e2-v2/figures
```

For the two-task scripted smoke, add
`--expected-tasks 2 --expected-seeds 1 --allow-dry-run` when generating the
stats. The tables and figures are then labeled scripted, not evidence. The
stats CLI accepts multiple JSONL shards, but rejects duplicate trials,
incomplete arm/task/seed blocks, mixed scripted/live inputs, and inconsistent
gate/hidden outcomes. Every concurrency level is analyzed separately.

Each seed provides one binary outcome per distinct task (all 6 public or all
10 hidden checks pass). The primary paired analysis for a three-seed run calls
a task solved if at least two seeds solved it. Wilson intervals and McNemar
tests apply to task-level outcomes; the 120 task/seed counts are descriptive,
not an independent sample of 120 tasks. The pooled table also shows the mean
number of solves per seed (out of 40) and task-cluster intervals for the pooled
solve fractions. All six arm comparisons are shown
with nominal two-sided exact p-values; the per-seed tables are sensitivity
checks, not separate discovery opportunities. Generalization beyond the 40
benchmark tasks is not demonstrated by these intervals.

For mean wall time, 8B and 32B active seconds, API-equivalent cost, and the
pooled public and hidden solve fractions, resample whole task IDs with replacement (10,000 draws,
a fixed seed, same draws across arms), keeping all seed observations from every
selected task. The Pareto plot compares pooled mean 32B active seconds and
pooled hidden-test accuracy with task-cluster bootstrap error bars. The latency
CDF includes every trial, whether or not it solves. The false-accept
denominator is the number of trials accepted at 8B, reported separately for both routing arms.

For the output digest manifest, after running both commands above:

```sh
shasum -a 256 trials.jsonl build/e2-v2/stats.json build/e2-v2/tables.md \
  build/e2-v2/figures/*.pdf build/e2-v2/figures/*.png > build/e2-v2/SHA256SUMS
shasum -a 256 -c build/e2-v2/SHA256SUMS
```
