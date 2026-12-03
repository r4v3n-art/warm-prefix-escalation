"""Analyze E2 v2 trial receipts without treating repeated seeds as new tasks."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import fmean

ARMS = ("direct_32b", "direct_32b_repair", "hybrid_traceback", "warm_raw")
ROUTING_ARMS = ("hybrid_traceback", "warm_raw")
OUTCOMES = {"public": ("public_passed", 6), "hidden": ("hidden_passed", 10)}
WORK = ("wall_s", "8b_active_s", "32b_active_s", "cost_usd")
ESTIMANDS = (*WORK, *(f"{o}_solve_rate" for o in OUTCOMES))
Z95 = 1.959963984540054


def wilson(successes, n):
    """Wilson score interval at 95%; null for an empty denominator."""
    if not 0 <= successes <= n:
        raise ValueError("invalid count")
    if not n:
        return None
    p = successes / n
    z2 = Z95 ** 2
    middle = (p + z2 / (2 * n)) / (1 + z2 / n)
    radius = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [0.0 if successes == 0 else max(0.0, middle - radius),
            1.0 if successes == n else min(1.0, middle + radius)]


def exact_mcnemar(a_only, b_only):
    """Conditional, two-sided binomial test on the discordant pairs."""
    if min(a_only, b_only) < 0:
        raise ValueError("negative discordance count")
    n = a_only + b_only
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)


def rates(flags):
    return {"solved": sum(flags), "n": len(flags),
            "rate": fmean(flags) if flags else None, "wilson95": wilson(sum(flags), len(flags))}


def pair(a, b):
    if a.keys() != b.keys() or not a:
        raise ValueError("outcomes are not paired")
    a_only = sum(a[k] and not b[k] for k in a)
    b_only = sum(b[k] and not a[k] for k in a)
    both = sum(a[k] and b[k] for k in a)
    return {"n": len(a), "both": both, "a_only": a_only, "b_only": b_only,
            "neither": len(a) - both - a_only - b_only,
            "delta_b_minus_a": (b_only - a_only) / len(a),
            "p_exact": exact_mcnemar(a_only, b_only)}


def validate(row):
    if not isinstance(row, dict):
        raise ValueError("receipt must be an object")
    if type(row.get("task_id")) is not str or not row["task_id"].strip():
        raise ValueError("missing task_id")
    if row.get("arm") not in ARMS:
        raise ValueError("unrecognized v2 arm")
    if type(row.get("seed")) is not int or type(row.get("concurrency")) is not int or row["concurrency"] < 1:
        raise ValueError("seed and positive concurrency must be integers")
    for key in ("dry_run", "escalated", "local_false_accept"):
        if type(row.get(key)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key, max_value in OUTCOMES.values():
        if type(row.get(key)) is not int or not 0 <= row[key] <= max_value:
            raise ValueError(f"{key} must be an integer in [0, {max_value}]")
    for key in WORK:
        value = row.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    for key in ("prompt_tokens", "completion_tokens"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    kept = row["arm"] in ROUTING_ARMS and not row["escalated"]
    if "kept_local" in row and (type(row["kept_local"]) is not bool or row["kept_local"] != kept):
        raise ValueError("kept_local disagrees with routing")
    if kept and row["public_passed"] != 6:
        raise ValueError("routing arm kept a trial that did not pass all six public tests")
    if row["local_false_accept"] != (kept and row["hidden_passed"] < 10):
        raise ValueError("local_false_accept disagrees with gate and grader receipts")


def read_jsonl(paths):
    output = []
    for path in paths:
        with Path(path).open() as f:
            for line_number, line in enumerate(f, 1):
                if line.strip():
                    try:
                        row = json.loads(line)
                        validate(row)
                    except (ValueError, OverflowError) as exc:
                        raise ValueError(f"{path}:{line_number}: {exc}") from exc
                    output.append(row)
    if not output:
        raise ValueError("no trial rows")
    return output


def _percentile(sorted_values, frac):
    rank = (len(sorted_values) - 1) * frac
    i = math.floor(rank)
    return sorted_values[i] * (1 - (rank - i)) + sorted_values[min(i + 1, len(sorted_values) - 1)] * (rank - i)


def _bootstrap(cluster_values, n_resamples, seed):
    """Draw tasks with replacement; a task contributes all seed observations."""
    rng = random.Random(seed)
    n_tasks = len(cluster_values[ARMS[0]])
    outputs = {a: [[] for _ in ESTIMANDS] for a in ARMS}
    for _ in range(n_resamples):
        draw = [rng.randrange(n_tasks) for _ in range(n_tasks)]
        for arm, task_vectors in cluster_values.items():
            for j, distribution in enumerate(outputs[arm]):
                distribution.append(fmean(task_vectors[i][j] for i in draw))
    result = {}
    for arm, task_vectors in cluster_values.items():
        result[arm] = {}
        for j, name in enumerate(ESTIMANDS):
            sample = sorted(outputs[arm][j])
            result[arm][name] = {"mean": fmean(vec[j] for vec in task_vectors),
                                 "ci95": [_percentile(sample, 0.025), _percentile(sample, 0.975)]}
    return result


def _group(rows, expected_tasks, expected_seeds, n_resamples, bootstrap_seed):
    by = {a: {} for a in ARMS}
    for r in rows:
        key = r["task_id"], r["seed"]
        if key in by[r["arm"]]:
            raise ValueError(f"duplicate arm/task/seed: {r['arm']}, {key}")
        by[r["arm"]][key] = r
    tasks = sorted(set(r["task_id"] for r in rows))
    seeds = sorted(set(r["seed"] for r in rows))
    if len(tasks) != expected_tasks or len(seeds) != expected_seeds:
        raise ValueError(f"expected {expected_tasks} tasks × {expected_seeds} seeds, got {len(tasks)} × {len(seeds)}")
    expected = {(t, s) for t in tasks for s in seeds}
    for a, mapping in by.items():
        if mapping.keys() != expected:
            missing = sorted(expected - mapping.keys())
            raise ValueError(f"unbalanced matrix for {a}; {len(missing)} missing trial(s), first: {missing[:4]}")

    arm_results = {}
    comparisons = []
    cluster_values = {}
    for a, mapping in by.items():
        cluster_values[a] = [
            tuple(fmean(mapping[t, s][key] for s in seeds) for key in WORK)
            + tuple(fmean(mapping[t, s][field] == threshold for s in seeds)
                    for field, threshold in OUTCOMES.values())
            for t in tasks
        ]
        scopes = {f"seed:{s}": {name: {t: mapping[t, s][key] == threshold for t in tasks}
                                for name, (key, threshold) in OUTCOMES.items()}
                  for s in seeds}
        if len(seeds) > 1:
            scopes["task_majority"] = {
                name: {t: sum(mapping[t, s][key] == threshold for s in seeds) > len(seeds) / 2 for t in tasks}
                for name, (key, threshold) in OUTCOMES.items()}
        descriptives = {}
        for name, (key, threshold) in OUTCOMES.items():
            solved = sum(r[key] == threshold for r in mapping.values())
            descriptives[name] = {"solved": solved, "n": len(mapping),
                                  "rate": solved / len(mapping),
                                  "mean_solved_per_seed": solved / len(seeds),
                                  "n_tasks_per_seed": len(tasks)}
        arm_results[a] = {
            "n_task_seeds": len(mapping),
            "solve_counts_descriptive": descriptives,
            "solve_inference": {scope: {o: rates(list(vals.values())) for o, vals in outcomes.items()}
                                for scope, outcomes in scopes.items()},
            "latencies_s": sorted(r["wall_s"] for r in mapping.values()),
        }
    outcomes = {(a, s, o): {t: by[a][(t, s)][field] == threshold for t in tasks}
                for a in ARMS for s in seeds for o, (field, threshold) in OUTCOMES.items()}
    comparisons_scopes = {f"seed:{s}": {(a, o): outcomes[a, s, o] for a in ARMS for o in OUTCOMES}
                          for s in seeds}
    if len(seeds) > 1:
        comparisons_scopes["task_majority"] = {
            (a, o): {t: sum(outcomes[a, s, o][t] for s in seeds) > len(seeds) / 2 for t in tasks}
            for a in ARMS for o in OUTCOMES}
    for scope, data in comparisons_scopes.items():
        for a, b in combinations(ARMS, 2):
            for o in OUTCOMES:
                comparisons.append({"scope": scope, "outcome": o, "arm_a": a, "arm_b": b,
                                    **pair(data[a, o], data[b, o])})
    false_accept = {}
    for arm in ROUTING_ARMS:
        kept = [r for r in by[arm].values() if not r["escalated"]]
        false_accept[arm] = {
            "runs": sum(r["local_false_accept"] for r in kept), "kept": len(kept),
            "rate": fmean(r["local_false_accept"] for r in kept) if kept else None,
            "by_seed": {str(s): rates([r["local_false_accept"] for r in kept if r["seed"] == s])
                        for s in seeds},
        }
    # A single cluster draw is shared across all arms, outcomes and work metrics.
    for a, stats in _bootstrap(cluster_values, n_resamples, bootstrap_seed).items():
        arm_results[a]["cluster_bootstrap"] = stats
    return {"n_tasks": len(tasks), "n_seeds": len(seeds), "seeds": seeds,
            "primary_paired_scope": "task_majority" if len(seeds) > 1 else f"seed:{seeds[0]}",
            "arms": arm_results, "paired_mcnemar": comparisons, "local_false_accept_by_arm": false_accept}


def analyze(rows, *, expected_tasks=40, expected_seeds=3, n_resamples=10_000,
            bootstrap_seed=31053, allow_dry_run=False):
    if expected_tasks < 1 or expected_seeds not in (1, 3) or n_resamples < 1:
        raise ValueError("expected positive tasks/resamples and exactly 1 or 3 seeds")
    if not rows:
        raise ValueError("no trial rows")
    for r in rows:
        validate(r)
    styles = {r["dry_run"] for r in rows}
    if len(styles) != 1:
        raise ValueError("do not combine dry and live receipts")
    dry_run = styles.pop()
    if dry_run and not allow_dry_run:
        raise ValueError("scripted smoke data; pass --allow-dry-run to render a labeled demo")
    groups = defaultdict(list)
    for r in rows:
        groups[r["concurrency"]].append(r)
    return {"study": "E2 v2", "dry_run": dry_run, "bootstrap_unit": "task",
            "bootstrap_resamples": n_resamples, "bootstrap_seed": bootstrap_seed,
            "groups": {str(c): _group(group, expected_tasks, expected_seeds, n_resamples, bootstrap_seed)
                       for c, group in sorted(groups.items())}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-tasks", type=int, default=40)
    p.add_argument("--expected-seeds", type=int, default=3)
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--bootstrap-seed", type=int, default=31053)
    p.add_argument("--allow-dry-run", action="store_true")
    a = p.parse_args()
    try:
        d = analyze(read_jsonl(a.receipts), expected_tasks=a.expected_tasks, expected_seeds=a.expected_seeds,
                    n_resamples=a.bootstrap_resamples, bootstrap_seed=a.bootstrap_seed,
                    allow_dry_run=a.allow_dry_run)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
