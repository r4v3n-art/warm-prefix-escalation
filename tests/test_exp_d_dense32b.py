from types import SimpleNamespace
import json

import pytest

from experiments.paper3.exp_d_dense32b_mlx import ROOT, frozen_thresholds, rich_stub


class CharTokenizer:
    def encode(self,s,add_special_tokens=False): return list(map(ord,s))
    def decode(self,ids): return ''.join(map(chr,ids))


def test_traceback_keeps_diagnostic_not_source():
    source = "def risky():\n    bogus_call()\n"
    v=SimpleNamespace(passed=3,total=6,tests={"test_x":{"status":"failure"}},
        output="solution.py:2: in risky\n    bogus_call()\nE   bogus_call()\nE   AssertionError: expected 5, got 2\n")
    s=rich_stub(CharTokenizer(),v,source)
    assert all(x in s for x in ("solution.py:2","test_x","expected 5, got 2"))
    assert "bogus_call" not in s
    v.output += "E   ValueError: "+ "y"*1000
    assert len(rich_stub(CharTokenizer(),v,source))<=300


@pytest.mark.skipif(not (ROOT / "exp_c_closed_loop_mlx.json").is_file(),
                    reason="requires the undistributed historical receipt exp_c_closed_loop_mlx.json")
def test_exact_frozen_folds():
    c=json.loads((ROOT/"exp_c_closed_loop_mlx.json").read_text())
    assign=frozen_thresholds(c)
    for r in c["rows"]:
        if r["arm"]=="c2_early_abort_promote":
            assert assign[r["task"]]==(r["threshold_fold"],r["threshold_tau"])
