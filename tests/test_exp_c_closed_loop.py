import json

import pytest

from experiments.paper3.exp_c_closed_loop_mlx import ROOT, calibrate, crosses


@pytest.mark.skipif(not (ROOT / "exp_a_capability_probe_mlx.json").is_file(),
                    reason="requires the undistributed historical receipt exp_a_capability_probe_mlx.json")
def test_training_folds_and_live_crossing():
    source = json.loads((ROOT/"exp_a_capability_probe_mlx.json").read_text())
    assignments, thresholds = calibrate(source)
    assert len(assignments) == 40 and len(thresholds) == 5
    for fold in thresholds:
        assert not set(fold["train_tasks"]) & set(fold["held_out_tasks"])
        assert fold["training_fp"] <= .2*fold["training_negatives"]
    flags = []
    for r in source["rows"]:
        _,tau = assignments[r["task"]]
        live = [p["margin"] for p in r["decode_telemetry"][:64]]
        flags.append(any(crosses(live[:t],tau) for t in range(32,len(live)+1)))
    cv = source["cross_validation"]["is_dead_end"]["signals"]["margin_w32_64"]
    assert flags == cv["fpr20_predictions"]


def test_strict_full_window():
    assert not crosses([0.]*31,1.)
    assert not crosses([1.]*32,1.)
    assert crosses([0.]*32,1.)
    assert not crosses([0.]*65,1.)
    assert not crosses([0.]*32,None)
