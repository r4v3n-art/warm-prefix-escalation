"""Render supplemental E2 v2 report and LaTeX tables from final receipts."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean, stdev

from analysis.e2_v2 import ARMS, OUTCOMES, ROUTING_ARMS, read_jsonl, wilson, _percentile


def summarize(rows, stats):
    arms = defaultdict(list)
    for row in rows:
        arms[row["arm"]].append(row)
    g = stats["groups"]["1"]
    if len(rows) != 480 or g["seeds"] != [42, 43, 44] or stats["dry_run"]:
        raise ValueError("final evidence must be the frozen 480 live trials")
    keys = {(r["task_id"], r["seed"], r["arm"]) for r in rows}
    if len(keys) != 480 or len({key[0] for key in keys}) != 40:
        raise ValueError("final receipt keys are not paired and complete")
    d = {(r["task_id"], r["seed"]): r for r in arms["direct_32b"]}
    summary, ladder = {}, {}
    for arm in ARMS:
        rs = arms[arm]
        if len(rs) != 120:
            raise ValueError("incomplete arm")
        result = {key: fmean(r[key] for r in rs) for key in (
            "wall_s", "8b_active_s", "32b_active_s", "prompt_tokens", "completion_tokens", "cost_usd")}
        result.update({o: dict(solved=(k := sum(r[field] == threshold for r in rs)),
                               trials=len(rs), rate=k / len(rs),
                               pooled_wilson95_descriptive=wilson(k, len(rs)),
                               seed_solve_rates=(rates := {
                                   str(s): fmean(r[field] == threshold for r in rs if r["seed"] == s)
                                   for s in g["seeds"]}),
                               seed_rate_sd=stdev(rates.values()))
                       for o, (field, threshold) in OUTCOMES.items()})
        result["cached_prompt_share"] = {}
        for tier in ("8b", "32b"):
            p = sum(r[f"{tier}_prompt_tokens"] for r in rs)
            c = sum(r[f"{tier}_cached_tokens"] for r in rs)
            if not 0 <= c <= p:
                raise ValueError("invalid cache telemetry")
            result["cached_prompt_share"][tier] = c / p if p else None
        wall = sorted(r["wall_s"] for r in rs)
        result.update(p95_wall_s=_percentile(wall, .95), energy_j_per_hidden_solve=None,
                      resumed_timings=sum(bool(r["timing_resumed"]) for r in rs),
                      false_accept=g["local_false_accept_by_arm"].get(arm))
        summary[arm] = result
        if arm not in ROUTING_ARMS:
            continue
        base = [d[r["task_id"], r["seed"]] for r in rs]
        kept = [(r, b) for r, b in zip(rs, base) if r["kept_local"]]
        esc = [(r, b) for r, b in zip(rs, base) if r["escalated"]]
        c1 = result["8b_active_s"]
        p1 = len(kept) / len(rs)
        avoided = sum(b["32b_active_s"] for _, b in kept) / len(rs)
        added = sum(r["32b_active_s"] - b["32b_active_s"] for r, b in esc) / len(rs)
        gap = c1 + added - avoided
        direct = fmean(r["32b_active_s"] for r in base)
        assert isclose(result["32b_active_s"] + c1 - direct, gap, abs_tol=1e-10)
        ladder[arm] = dict(p1=p1, c1_mean_small_active_s=c1,
                           c2_direct_mean_active_s=direct,
                           c2_on_keeps_mean_active_s=avoided / p1 if kept else None,
                           delta_on_escalations_mean_active_s=added / (1-p1) if esc else None,
                           weighted_added_active_s=added, weighted_avoided_active_s=avoided,
                           paired_active_gap_s=gap,
                           paired_wall_gap_s=result["wall_s"]-fmean(r["wall_s"] for r in base))
    return dict(arms=summary, paired_active_ladder=ladder,
                primary_paired_mcnemar=[p for p in g["paired_mcnemar"]
                                        if p["scope"] == g["primary_paired_scope"]])


def pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def report_rows(d):
    solve, work, paired, ladder = [], [], [], []
    for a, x in d["arms"].items():
        def outcome(o):
            r = x[o]
            lo, hi = r["pooled_wilson95_descriptive"]
            return f"{r['solved']}/{r['trials']} ({pct(r['rate'])}) [{pct(lo)}, {pct(hi)}]"
        solve.append([a, outcome("public"), outcome("hidden"), pct(x["hidden"]["seed_rate_sd"])])
        work.append([a, f"{x['wall_s']:.3f}", f"{x['p95_wall_s']:.3f}",
                     f"{x['8b_active_s']:.3f}", f"{x['32b_active_s']:.3f}",
                     *[pct(x["cached_prompt_share"][tier]) for tier in ("8b", "32b")],
                     str(round(x["prompt_tokens"])), str(round(x["completion_tokens"])), "n/a"])
    for p in d["primary_paired_mcnemar"]:
        paired.append([p["arm_a"], p["arm_b"], p["outcome"], str(p["a_only"]),
                       str(p["b_only"]), pct(p["delta_b_minus_a"]), f'{p["p_exact"]:.6g}'])
    for a, x in d["paired_active_ladder"].items():
        ladder.append([a, pct(x["p1"]), *[f"{x[k]:+.3f}" for k in (
            "c1_mean_small_active_s", "weighted_added_active_s", "weighted_avoided_active_s",
            "paired_active_gap_s", "paired_wall_gap_s")]])
    return {
        "solves": (["Arm", "Public solves [Wilson]", "Held-out solves [Wilson]", "Held-out seed SD"], solve),
        "work": (["Arm", "Wall s", "P95 wall s", "8B active s", "32B active s", "8B cached",
                  "32B cached", "Prompt tokens", "Output tokens", "J / solve"], work),
        "paired": (["Arm A", "Arm B", "Outcome", "A only", "B only", "B-A", "Exact p"], paired),
        "ladder": (["Arm", "p1", "Small s", "Added s", "Avoided s", "Active gap s", "Wall gap s"], ladder),
    }


def render(receipts, stats_path, out, tables, check=False):
    stats = json.loads(stats_path.read_text())
    d = summarize(read_jsonl([receipts]), stats)
    d["receipts_sha256"] = sha256(receipts.read_bytes()).hexdigest()
    d["stats_sha256"] = sha256(stats_path.read_bytes()).hexdigest()
    notes = ("E2 v2 uses the four frozen arms; no standalone small-only arm was run. "
             "Pooled Wilson intervals are descriptive because seeds share tasks. "
             "Use the task-cluster bootstrap and task-majority McNemar tests for inference; "
             "nominal p-values are not multiplicity-adjusted. Seed SD is descriptive. "
             "Cache shares are cached prompt tokens divided by prompt tokens, not request hit rates. "
             "No whole-system energy was recorded. The ladder is paired active seconds: "
             "small plus added minus avoided, with a separate measured wall gap. "
             "Avoided cost conditions on local keeps and added cost on escalations; "
             "unconditional direct latency cannot be substituted into both terms.")
    sections = ["# E2 v2 final tables", notes]
    files = {out / "final-metrics.json": json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n"}
    for name, (header, rows) in report_rows(d).items():
        sections += [f"## {name.title()}", "\n".join(
            "| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows])]
        def tex(cell):
            return cell.replace("_",r"\_").replace("%",r"\%")
        files[tables / f"e2-v2-{name}.tex"] = "\n".join([
            "% Generated by analysis/e2_v2_final_tables.py. " + notes,
            r"\begin{tabular}{@" + "{}" + "l" + "r"*(len(header)-1) + "@{}}",
            r"\toprule", " & ".join(map(tex, header)) + r" \\", r"\midrule",
            *(" & ".join(map(tex, r)) + r" \\" for r in rows),
            r"\bottomrule", r"\end{tabular}", ""])
    sections += [f"Receipts SHA-256: `{d['receipts_sha256']}`.",
                 f"Stats SHA-256: `{d['stats_sha256']}`."]
    files[out / "final-tables.md"] = "\n\n".join(sections) + "\n"
    for path, content in files.items():
        if check:
            if path.read_text() != content:
                raise ValueError(f"regeneration mismatch: {path.name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("stats", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    render(a.receipts, a.stats, a.out, a.tables, a.check)
