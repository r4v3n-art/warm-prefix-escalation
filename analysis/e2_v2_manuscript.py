"""Replay manuscript timing and pairing tables without private candidate text."""
import argparse
import json
from pathlib import Path
import sqlite3
from statistics import fmean

from analysis.e2_v2 import ARMS, ROUTING_ARMS, pair
from benchmarks.coding_tasks_p3 import TIERS

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
TIMING = E / "e2-v2/stage-receipts.jsonl"
TAB = ROOT / "paper/tables"
NAMES = dict(zip(ARMS, ("Direct 32B", "32B + repair", "Traceback", "Raw warm")))


def save(path, content, check):
    if check:
        if path.read_text() != content:
            raise ValueError(f"Replay differs: {path}")
    else:
        path.write_text(content)


def projection(db, rows):
    # SQL projects elapsed time only. No source, prompts or verifier text
    # enter the public evidence. Hidden grading is not in the timed receipts.
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as con:
        grades = dict(con.execute("SELECT key, json_extract(verdict,'$.wall_s') FROM grades"))
        calls = dict(con.execute("SELECT key, json_extract(receipt,'$.wall_s') FROM calls"))
    for r in rows:
        t, seed, arm = (r[k] for k in ("task_id", "seed", "arm"))
        key = json.dumps([t, seed, arm], separators=(",", ":"))
        n = r["8b_calls"] + r["32b_calls"]
        ids = [f"{key}:{i}" for i in range(1, n + 1)]
        yield dict(task_id=t, seed=seed, arm=arm,
                   public_verifier_s=[grades[k] for k in ids],
                   call_outer_s=[calls[k] for k in ids])


def derive(rows, timing):
    by = {a: [] for a in ARMS}
    assert len(rows) == len(timing) == 480
    for r, t in zip(rows, timing):
        assert all(r[k] == t[k] for k in ("task_id", "seed", "arm"))
        r = dict(r)
        calls, grades = t["call_outer_s"], t["public_verifier_s"]
        assert len(calls) == len(grades) == r["8b_calls"] + r["32b_calls"]
        r["public_verifier_s"] = sum(grades)
        r["draft_verify_s"] = calls[0] + grades[0] if r["8b_calls"] else 0
        r["remaining_s"] = r["wall_s"] - r["draft_verify_s"]
        r["other_s"] = r["wall_s"] - r["8b_active_s"] - r["32b_active_s"] - r["public_verifier_s"]
        by[r["arm"]].append(r)
    fields = ("8b_active_s", "public_verifier_s", "32b_active_s", "other_s", "wall_s")
    stage = {a: {k: fmean(r[k] for r in rs) for k in fields} for a, rs in by.items()}
    seqs = [(ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[2], ARMS[3]),
            (ARMS[3], ARMS[0]), (ARMS[3], ARMS[1])]
    hidden_pairs = []
    for a, b in seqs:
        x = {}
        for unit in (a, b):
            x[unit] = {(r["task_id"], r["seed"]): r["hidden_passed"] == 10 for r in by[unit]}
        taskids = sorted({k[0] for k in x[a]})
        maj = {u: {t: sum(x[u][t, s] for s in (42, 43, 44)) >= 2
                   for t in taskids} for u in (a, b)}
        hidden_pairs.append(dict(a=a, b=b, pooled_descriptive=pair(x[a], x[b]),
                                 majority=pair(maj[a], maj[b]),
                                 seeds={s: pair(*[{t: x[u][t, s] for t in taskids}
                                                   for u in (a, b)]) for s in (42, 43, 44)}))
    budgets = {}
    for group in ("all", "easy"):
        budgets[group] = {}
        for a in ROUTING_ARMS:
            rx, bx = [[r for r in by[u] if group == "all" or TIERS[r["task_id"]] == group]
                      for u in (a, "direct_32b_repair")]
            assert len(rx) == len(bx)
            e = [r for r in rx if r["escalated"]]
            assert e
            base = fmean(r["wall_s"] for r in bx)
            actual = fmean(r["draft_verify_s"] for r in rx)
            downstream = fmean(r["remaining_s"] for r in rx)
            conditional = fmean(r["32b_active_s"] for r in e)
            budgets[group][a] = dict(n=len(rx), keeps=len(rx)-len(e), escalations=len(e),
                escalation_rate=len(e)/len(rx), repair_wall_s=base, actual_draft_verify_s=actual,
                downstream_s=downstream, conditional_32b_active_s=conditional,
                conditional_32b_active_ratio_to_repair_wall=conditional/base,
                dense_active_ratio_to_repair_active=fmean(r["32b_active_s"] for r in rx) /
                    fmean(r["32b_active_s"] for r in bx),
                active_only_budget_s=base-fmean(r["32b_active_s"] for r in rx),
                wall_budget_s=base-downstream,
                wall_budget_vs_full_cohort_baseline_s=stage["direct_32b_repair"]["wall_s"]-downstream)
    return dict(stages=stage, hidden_pairs=hidden_pairs, budgets=budgets,
                telemetry_limits={"swap_cold_prefill_s": None, "c2_s": None,
                                  "32b_prefill_s": None, "32b_decode_s": None, "energy_j": None})


def tab(path, columns, head, body, check):
    start = r"\begin{tabular}{@{}"+columns+r"@{}}"
    lines = [start, r"\toprule", head + r" \\", r"\midrule",
             *[" & ".join(r) + r" \\" for r in body], r"\bottomrule", r"\end{tabular}"]
    save(TAB / f"e2-v2-{path}.tex", "\n".join(lines)+"\n", check)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--project-timing-from", type=Path)
    args = cli.parse_args()
    rows = [json.loads(l) for l in (E/"e2_v2_3seed.jsonl").read_text().splitlines()]
    if args.project_timing_from:
        save(TIMING, "".join(json.dumps(r, sort_keys=True)+"\n"
                             for r in projection(args.project_timing_from, rows)), False)
    data = derive(rows, [json.loads(l) for l in TIMING.read_text().splitlines()])
    save(E/"e2-v2/manuscript-stats.json", json.dumps(data, indent=2, sort_keys=True)+"\n", args.check)
    witnesses = ["import EscalationLadder", "", "namespace EscalationLadder", "",
                 "/- E2 v2 plug-ins, generated from receipt means rounded to microseconds.",
                 "The network/compute regime itself is not machine-verified. -/"]
    for group in ("all", "easy"):
        x = data["budgets"][group]["hybrid_traceback"]
        b, r = (round(x[k]*1_000_000) for k in ("repair_wall_s", "downstream_s"))
        e, n = x["escalations"], x["n"]
        witnesses += [
            f"theorem e2v2_{group}_draft_budget (T : Rat) :",
            f"    smallFirst (1 - ({e} : Rat) / {n}) T ({b} / 1000000)",
            f"      (({r} / 1000000) / (({e} : Rat) / {n}) - {b} / 1000000)",
            f"    < largeOnly ({b} / 1000000) ↔ T < ({b-r} : Rat) / 1000000 := by",
            f"  have h : (1 - (1 - ({e} : Rat) / {n})) *",
            f"      ({b} / 1000000 + (({r} / 1000000) / (({e} : Rat) / {n}) - {b} / 1000000))",
            f"      = ({r} : Rat) / 1000000 := by grind",
            "  unfold smallFirst largeOnly",
            "  rw [h]",
            "  grind",
            "",
            f"#print axioms e2v2_{group}_draft_budget",
            "",
        ]
    save(ROOT/"lean/paper3/E2V2Budgets.lean",
         "\n".join(witnesses+["end EscalationLadder", ""]), args.check)
    tab("stages", "lrrrrr", "Arm & 8B request & Public checks & 32B active & Other & Wall",
        [[NAMES[a], *[f"{v:.3f}" for v in s.values()]] for a, s in data["stages"].items()], args.check)
    body = []
    for p in data["hidden_pairs"]:
        body.append([f'{NAMES[p["a"]]} vs. {NAMES[p["b"]]}',
                     *[f'{o["a_only"]}/{o["b_only"]} & {o["p_exact"]:.4f}'
                       for o in (p["majority"], p["pooled_descriptive"])]])
    tab("heldout-pairs", "lrrrr", r"First vs.\ second & 40 pairs & $p$ & 120 pairs & $p$", body, args.check)
    tab("budgets", "llrrrrr", r"Scope & Policy & Kept & Repair wall & Actual $T$ & Active ceiling & Wall ceiling",
        [[group.title(), NAMES[a], f'{x["keeps"]}/{x["n"]}',
          *[f'{x[k]:.3f}' for k in ("repair_wall_s", "actual_draft_verify_s",
                                    "active_only_budget_s", "wall_budget_s")]]
         for group, rec in data["budgets"].items() for a, x in rec.items()], args.check)


if __name__ == "__main__":
    main()
