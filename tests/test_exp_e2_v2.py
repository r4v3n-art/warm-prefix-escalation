"""No MLX, Docker, or model weights required for the v2 routing contract."""
from types import SimpleNamespace
import json
import subprocess
import sys

from experiments.paper3.exp_e2_v2 import ARMS, DryBackend, SMOKE, run_policies


def test_hidden_comes_after_entire_sweep_and_does_not_reroute():
    class Spy(DryBackend):
        hidden_started = False
        routing = []
        def generate(self,tier,task,suffix,seed,repair=False):
            assert not self.hidden_started
            self.routing.append((tier,task.name,seed,repair,suffix))
            return super().generate(tier,task,suffix,seed,repair)
        def hidden(self,task,text):
            self.hidden_started=True
            return super().hidden(task,text)
    b=Spy()
    rows=run_policies([SimpleNamespace(name=n) for n in SMOKE], [42], b, dry_run=True)
    assert len(rows)==8
    assert {r["arm"] for r in rows}==set(ARMS)
    by_arm={r["arm"]:r for r in rows if r["task_id"]==SMOKE[1]}
    assert by_arm["direct_32b"]["32b_calls"]==1
    assert by_arm["direct_32b_repair"]["32b_calls"]==2
    assert by_arm["hybrid_traceback"]["handoff"]=="traceback"
    assert by_arm["warm_raw"]["handoff"]=="raw"
    assert sum(r["local_false_accept"] for r in rows)==2
    assert [x for x in b.routing if x[3]]==[("32b",SMOKE[1],42,True,"synthetic public failure")]


def test_dry_entrypoint_writes_numeric_receipts_only(tmp_path):
    out=tmp_path/"dry.jsonl"
    cmd=[sys.executable,"-m","experiments.paper3.exp_e2_v2","--smoke","--seeds","1","--output",str(out)]
    subprocess.run(cmd,check=True,capture_output=True)
    raw=out.read_text()
    rows=[json.loads(line) for line in raw.splitlines()]
    assert len(rows)==8 and {r["seed"] for r in rows}=={42}
    assert all(r["dry_run"] is True and r["concurrency"]==1 for r in rows)
    assert "synthetic public failure" not in raw
    assert all(r["prompt_tokens"]==r["8b_prompt_tokens"]+r["32b_prompt_tokens"] for r in rows)
    r=subprocess.run(cmd,capture_output=True)
    assert r.returncode!=0 and out.read_text()==raw
