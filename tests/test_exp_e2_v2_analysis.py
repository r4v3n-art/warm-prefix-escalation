import json
from pathlib import Path
import subprocess
import sys

import pytest

from analysis.e2_v2 import ARMS, analyze, exact_mcnemar, read_jsonl, wilson


def _rows(seeds=(42,), n=2, dry=False):
    for i, arm in enumerate(ARMS):
        for s in seeds:
            for t in range(n):
                kept = arm == "hybrid_traceback" and t == 0
                yield dict(task_id=f"task-{t}", arm=arm, seed=s, concurrency=1,
                           dry_run=dry, public_passed=6, escalated=arm in ("hybrid_traceback", "warm_raw") and not kept,
                           hidden_passed=9 if (kept or (i == 3 and s == 42)) else 10,
                           kept_local=kept, local_false_accept=kept,
                           prompt_tokens=10, completion_tokens=3,
                           wall_s=3+t, cost_usd=(i+1)/100,
                           **{"32b_active_s": 0 if kept else i+t, "8b_active_s": int(kept)})


def test_wilson_and_exact_mcnemar():
    assert wilson(0, 0) is None
    assert wilson(0, 40) == pytest.approx((0, 0.0876216))
    assert wilson(20, 40) == pytest.approx((0.351995, 0.648005))
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(5, 0) == 0.0625
    assert exact_mcnemar(6, 1) == 0.125


def test_task_majority_and_task_cluster_intervals():
    g = analyze(list(_rows((42, 43, 44))), expected_tasks=2)["groups"]["1"]
    assert g["primary_paired_scope"] == "task_majority"
    assert g["local_false_accept_by_arm"]["hybrid_traceback"]["runs"] == g["local_false_accept_by_arm"]["hybrid_traceback"]["kept"] == 3
    assert len(g["paired_mcnemar"]) == 48  # all six pairs, both outcomes, 4 scopes
    raw = g["arms"]["warm_raw"]
    descriptive = raw["solve_counts_descriptive"]["hidden"]
    assert descriptive == {"solved": 4, "n": 6, "rate": 2/3,
                           "mean_solved_per_seed": 4/3, "n_tasks_per_seed": 2}
    assert raw["cluster_bootstrap"]["public_solve_rate"] == {"mean": 1, "ci95": [1, 1]}
    assert g["arms"]["hybrid_traceback"]["cluster_bootstrap"]["8b_active_s"] == {
        "mean": 0.5, "ci95": [0, 1]}
    assert raw["solve_inference"]["task_majority"]["hidden"]["solved"] == 2
    assert raw["cluster_bootstrap"]["hidden_solve_rate"]["ci95"] == pytest.approx([2/3, 2/3])
    wall = raw["cluster_bootstrap"]["wall_s"]
    assert wall == {"mean": 3.5, "ci95": [3, 4]}
    assert raw["latencies_s"] == [3, 3, 3, 4, 4, 4]
    assert all(p["n"] == 2 for p in g["paired_mcnemar"])


def test_fails_closed_on_unpaired_or_bad_receipts(tmp_path):
    rows = list(_rows())
    kw = dict(expected_tasks=2, expected_seeds=1, n_resamples=10)
    with pytest.raises(ValueError, match="unbalanced"):
        analyze(rows[:-1], **kw)
    with pytest.raises(ValueError, match="duplicate"):
        analyze(rows + [rows[0]], **kw)
    with pytest.raises(ValueError, match="SCRIPTED|scripted"):
        analyze(list(_rows(dry=True)), **kw)
    rows[0]["local_false_accept"] = True
    f = tmp_path / "input.jsonl"
    f.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="input.jsonl:1: local_false_accept"):
        read_jsonl([f])


def test_cli_scripted_reporting(tmp_path):
    root = Path(__file__).resolve().parents[1]
    receipt = tmp_path / "smoke.jsonl"
    receipt.write_text("".join(json.dumps(row) + "\n" for row in _rows(dry=True)))
    stats, markdown = tmp_path / "stats.json", tmp_path / "tables.md"
    subprocess.run([sys.executable, "-m", "analysis.e2_v2", str(receipt), "--output", str(stats),
                    "--expected-tasks", "2", "--expected-seeds", "1", "--allow-dry-run"], cwd=root, check=True)
    subprocess.run([sys.executable, "scripts/generate_tables.py", str(stats), "--output", str(markdown)],
                   cwd=root, check=True)
    assert "SCRIPTED SMOKE" in markdown.read_text()
    assert "Exact paired McNemar" in markdown.read_text()
    assert "Public mean per seed" in markdown.read_text()
    assert "8B active s" in markdown.read_text()
