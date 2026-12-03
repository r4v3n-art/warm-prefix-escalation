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


def test_private_checkpoints_resume_calls_and_repair_torn_public_rows(tmp_path):
    from benchmarks.coding_verifier import Verdict
    from experiments.paper3.exp_e2_v2 import LiveState, arm_key, arm_order
    import sqlite3
    import pytest

    tasks=[SimpleNamespace(name=n) for n in SMOKE]
    seeds=[42]
    keys=[arm_key(t,s,a) for t,s,a in arm_order(tasks,seeds)]
    manifest={"ordered_keys":keys,"seeds":seeds}
    out=tmp_path/"out.jsonl"
    ledger=tmp_path/"state.sqlite"

    class Backend(DryBackend):
        def __init__(self): self.gens,self.hidden_gens=0,[]
        def generate(self,*args,**kwargs):
            self.gens+=1
            return super().generate(*args,**kwargs)
        def public(self,task,text):
            q=super().public(task,text)
            return Verdict("passed" if q.full_pass else "test_failed",q.passed,q.total,0,{},"private")
        def hidden(self,task,text):
            self.hidden_gens.append(self.gens)
            return super().hidden(task,text)

    class FailSecondGrade(Backend):
        def public(self,*args):
            if self.gens==2:
                raise RuntimeError("mock interruption")
            return super().public(*args)

    with sqlite3.connect(ledger) as db:
        state=LiveState(db,out,manifest,resume=False)
        fail=FailSecondGrade()
        with pytest.raises(RuntimeError,match="mock interruption"):
            run_policies(tasks,seeds,fail,dry_run=True,state=state)
        assert fail.gens==2 and not fail.hidden_gens and not out.exists()
        assert db.execute("select count(*) from calls").fetchone()==(2,)
        assert db.execute("select count(*) from candidates").fetchone()==(1,)

    with sqlite3.connect(ledger) as db:
        state=LiveState(db,out,manifest,resume=True)
        interrupted=state._append
        def torn(line):
            if len(state.published)==2:
                with out.open("ab") as f:
                    f.write(line[:17])
                raise RuntimeError("mock torn append")
            return interrupted(line)
        state._append=torn
        b=Backend()
        with pytest.raises(RuntimeError,match="torn"):
            run_policies(tasks,seeds,b,dry_run=True,state=state)
        expected_calls=sum(r["8b_calls"]+r["32b_calls"] for r in run_policies(tasks,seeds,DryBackend(),dry_run=True))
        assert b.gens==expected_calls-2
        assert len(b.hidden_gens)==2 and all(n==b.gens for n in b.hidden_gens)

    with sqlite3.connect(ledger) as db:
        state=LiveState(db,out,manifest,resume=True)
        assert len(out.read_text().splitlines())==2
        finish=Backend()
        receipts=run_policies(tasks,seeds,finish,dry_run=True,state=state)
        assert finish.gens==0 and len(finish.hidden_gens)==6
        assert len(receipts)==8 and all(row["hidden_passed"]>=0 for row in receipts)
        assert len(out.read_text().splitlines())==8 and "private" not in out.read_text()
        with pytest.raises(ValueError,match="provenance"):
            LiveState(db,out,dict(manifest,seeds=[43]),resume=True)


def test_resumed_wall_includes_replayed_generation_and_public_grader_not_downtime(tmp_path,monkeypatch):
    from benchmarks.coding_verifier import Verdict
    from experiments.paper3 import exp_e2_v2 as mod
    import sqlite3
    import pytest
    clock=[0.]
    monkeypatch.setattr(mod,"monotonic",lambda:clock[0])
    task=SimpleNamespace(name=SMOKE[1])
    tasks,seeds=[task],[42]
    manifest={"ordered_keys":[mod.arm_key(t,s,a) for t,s,a in mod.arm_order(tasks,seeds)]}
    out=tmp_path/"output.jsonl"
    dbpath=tmp_path/"state.sqlite"

    class Timed(DryBackend):
        def __init__(self,interrupt=False): self.interrupt=interrupt
        def generate(self,tier,task,suffix,seed,repair=False):
            if repair and self.interrupt:
                raise RuntimeError("stop after first grade")
            clock[0]+=2
            return super().generate(tier,task,suffix,seed,repair)
        def public(self,task,text):
            clock[0]+=3
            p=super().public(task,text)
            return Verdict("passed" if p.full_pass else "test_failed",p.passed,p.total,0,{},"")

    with sqlite3.connect(dbpath) as db:
        with pytest.raises(RuntimeError,match="stop after"):
            mod.run_policies(tasks,seeds,Timed(True),dry_run=False,state=mod.LiveState(db,out,manifest,resume=False))
    clock[0]+=1000  # downtime excluded
    with sqlite3.connect(dbpath) as db:
        rows=mod.run_policies(tasks,seeds,Timed(),dry_run=False,state=mod.LiveState(db,out,manifest,resume=True))
    by_arm={row["arm"]:row for row in rows}
    assert by_arm["direct_32b"]["wall_s"]==5 and not by_arm["direct_32b"]["timing_resumed"]
    assert by_arm["direct_32b_repair"]["wall_s"]==10 and by_arm["direct_32b_repair"]["timing_resumed"]


def test_infrastructure_error_aborts_before_public_routing_or_hidden_scoring():
    from types import SimpleNamespace
    import pytest
    from benchmarks.coding_tasks_p3 import TASKS
    from experiments.paper3.exp_e2_v2 import DryBackend, run_policies

    class BrokenPublic(DryBackend):
        generated = 0

        def generate(self, *args, **kwargs):
            self.generated += 1
            return super().generate(*args, **kwargs)

        def public(self, task, text):
            return SimpleNamespace(status="verifier_error", passed=0, total=6, full_pass=False)

    class BrokenHidden(DryBackend):
        def hidden(self, task, text):
            return SimpleNamespace(status="verifier_error", passed=0, total=10, full_pass=False)

    backend = BrokenPublic()
    with pytest.raises(RuntimeError, match="Public grader infrastructure failed"):
        run_policies(TASKS[:1], (42,), backend, dry_run=True)
    assert backend.generated == 1
    with pytest.raises(RuntimeError, match="Hidden grader infrastructure failed"):
        run_policies(TASKS[:1], (42,), BrokenHidden(), dry_run=True)
