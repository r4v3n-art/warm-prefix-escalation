from analysis.e2_v2 import ARMS, ROUTING_ARMS, analyze
from analysis.e2_v2_final_tables import summarize


def test_paired_resource_decomposition_and_energy_null():
    rows = []
    for task_len in range(40):
        for seed in [42, 43, 44]:
            for arm in ARMS:
                route = arm in ROUTING_ARMS
                kept = route and task_len % 2 == 0
                large = 0 if kept else (13 if route else 10)
                small = 2 if route else 0
                rows.append(dict(
                    task_id=f"task-{task_len}", seed=seed, arm=arm, concurrency=1,
                    dry_run=False, kept_local=kept, timing_resumed=False,
                    escalated=route and not kept, local_false_accept=False,
                    public_passed=6, hidden_passed=10, wall_s=large+small+1,
                    prompt_tokens=100, completion_tokens=10, cost_usd=0,
                    **{"8b_active_s":small, "32b_active_s":large,
                       "8b_prompt_tokens":100 if route else 0, "8b_cached_tokens":80 if route else 0,
                       "32b_prompt_tokens":100 if large else 0, "32b_cached_tokens":90 if large else 0}))
    result = summarize(rows, analyze(rows, n_resamples=10))
    metrics = result["arms"]["hybrid_traceback"]
    assert metrics["hidden"]["solved"] == 120
    assert metrics["cached_prompt_share"] == {"8b": .8, "32b": .9}
    assert metrics["energy_j_per_hidden_solve"] is None
    cost = result["paired_active_ladder"]["hybrid_traceback"]
    assert cost["p1"] == .5 and cost["delta_on_escalations_mean_active_s"] == 3
    assert cost["paired_active_gap_s"] == cost["paired_wall_gap_s"] == -1.5
