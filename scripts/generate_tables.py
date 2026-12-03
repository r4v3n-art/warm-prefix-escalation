#!/usr/bin/env python3
"""Render E2 v2 Markdown and figures. This does not change paper/ or v1 evidence."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.e2_v2 import ARMS, OUTCOMES, WORK
from analysis.e2_v2_figures import figures


def _table(header, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [header, ["---"] * len(header), *rows])


def _rate(x):
    return "n/a" if x is None else f"{x:.1%}"


def _counts(r):
    return f"{r['solved']}/{r['n']} ({_rate(r['rate'])})"


def _mean_solve(r):
    return f"{r['mean_solved_per_seed']:.2f}/{r['n_tasks_per_seed']}"


def _solve_point(r, bootstrap):
    lo, hi = bootstrap["ci95"]
    return f"{_counts(r)} [{_rate(lo)}, {_rate(hi)}]"


def _wilson(r):
    ci = r["wilson95"]
    return f"{_counts(r)} [{_rate(ci[0])}, {_rate(ci[1])}]" if ci else _counts(r)


def _ci(r, sig):
    lower, upper = r["ci95"]
    return f"{r['mean']:.{sig}f} [{lower:.{sig}f}, {upper:.{sig}f}]"


def render(d):
    sections = ["# Experiment E2 v2"]
    if d["dry_run"]:
        sections.append("**SCRIPTED SMOKE. These numbers are not benchmark observations.**")
    sections.append("Pooled task/seed counts are descriptive. Wilson intervals are at task level (within each seed and across seeds using task-majority solves). Exact two-sided McNemar tests match the same tasks between arms; nominal p-values are not multiplicity-adjusted. The primary scope with three seeds is task majority; per-seed results are sensitivity checks.")
    sections.append(f"Pooled solve-rate, work and figure intervals are 95% percentile bootstrap intervals ({d['bootstrap_resamples']:,} draws, resampling tasks while retaining all seed observations for each selected task). API-equivalent cost is not measured expenditure.")
    for c, g in d["groups"].items():
        sections.append(f"## Concurrency {c}: {g['n_tasks']} tasks × {g['n_seeds']} seed(s)")
        sections.append("### Pooled outcomes and mean per seed")
        sections.append(_table(["Arm", "Public pooled [cluster 95% CI]", "Public mean per seed",
                               "Hidden pooled [cluster 95% CI]", "Hidden mean per seed"], [
            [arm, *[value for o in OUTCOMES
                    for value in (_solve_point(r["solve_counts_descriptive"][o], r["cluster_bootstrap"][f"{o}_solve_rate"]),
                                  _mean_solve(r["solve_counts_descriptive"][o]))]]
            for arm, r in g["arms"].items()
        ]))
        sections.append("### Mean work per trial [cluster 95% CI]")
        sections.append(_table(["Arm", "Wall s", "8B active s", "32B active s", "API-equivalent USD"], [
            [a, *(_ci(g["arms"][a]["cluster_bootstrap"][m], 6 if m == "cost_usd" else 3) for m in WORK)]
            for a in ARMS
        ]))
        sections.append("### Solve rate and Wilson 95% interval")
        sections.append(_table(["Arm", "Scope", "Public solves", "Hidden solves"], [
            [arm, scope, *(_wilson(outcomes[o]) for o in OUTCOMES)]
            for arm in ARMS for scope, outcomes in g["arms"][arm]["solve_inference"].items()
        ]))
        sections.append("### Local false accepts\n\nDenominator: trials accepted at the 8B tier. A false accept failed at least one hidden test.")
        fa = g["local_false_accept_by_arm"]
        sections.append(_table(["Arm", "False accepted / locally kept (descriptive)"],
                               [[arm, f"{r['runs']}/{r['kept']} ({_rate(r['rate'])})"]
                                for arm, r in fa.items()]))
        sections.append(_table(["Arm", "Seed", "False accepted / locally kept (Wilson 95%)"],
                               [[arm, s, _wilson(r)] for arm, results in fa.items()
                                for s, r in results["by_seed"].items()]))
        sections.append(f"### Exact paired McNemar tests\n\nPrimary pairing: `{g['primary_paired_scope']}`. Positive delta favors arm B.")
        sections.append(_table(["Scope", "Outcome", "A", "B", "N", "Both", "A only", "B only", "Neither", "B−A", "Exact p"],
                               [[p["scope"], p["outcome"], p["arm_a"], p["arm_b"], p["n"], p["both"],
                                 p["a_only"], p["b_only"], p["neither"], f'{p["delta_b_minus_a"]:+.1%}',
                                 f'{p["p_exact"]:.6g}'] for p in g["paired_mcnemar"]]))
    return "\n\n".join(sections) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stats", type=Path)
    p.add_argument("--output", type=Path, required=True, help="Markdown destination")
    p.add_argument("--figures", type=Path, help="PDF/PNG output directory (optional)")
    a = p.parse_args()
    try:
        summary = json.loads(a.stats.read_text())
        if summary.get("study") != "E2 v2":
            raise ValueError("expected E2 v2 analysis JSON")
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(render(summary))
        if a.figures:
            for path in figures(summary, a.figures):
                print(path)
    except (ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
