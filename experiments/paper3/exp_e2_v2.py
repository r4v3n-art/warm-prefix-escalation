"""E2 v2: compare paired warm routing policies; grade hidden tests after freezing final candidates."""
import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from time import monotonic

ARMS = ("direct_32b", "direct_32b_repair", "hybrid_traceback", "warm_raw")
TEMP = 0.2
CAP = 1024
PREFIX = 8176
RATES = {"8b": (0., 0., 0.), "32b": (1., .1, 3.)}  # per 1M; API-equivalent, not charges
SMOKE = ("interval-merger", "topological-order")


@dataclass(frozen=True)
class Call:
    text: str
    prompt: int
    cached: int
    completion: int
    seconds: float

    def __post_init__(self):
        for n in (self.prompt,self.cached,self.completion):
            if type(n) is not int or n<0:
                raise ValueError("Invalid token receipt")
        if self.cached>self.prompt or not math.isfinite(self.seconds) or self.seconds<0:
            raise ValueError("Invalid token receipt")


def run_policies(tasks, seeds, backend, *, dry_run):
    """No hidden feedback reaches the generator, verifier gate, selector, or later arms."""
    pending=[]
    for task_idx,task in enumerate(tasks):
        for seed_idx,seed in enumerate(seeds):
            # Counterbalance position in the serial arm order.
            i=(task_idx+seed_idx)%len(ARMS)
            for arm in ARMS[i:]+ARMS[:i]:
                start=monotonic()
                calls={tier:[] for tier in RATES}
                def generate(tier,suffix="",repair=False):
                    call=backend.generate(tier,task,suffix,seed,repair=repair)
                    calls[tier].append(call)
                    return call.text

                kept=False
                escalated=False
                handoff="none"
                if arm.startswith("direct_"):
                    final=generate("32b")
                    public=backend.public(task,final)
                    first_public=public.passed
                    if arm=="direct_32b_repair" and not public.full_pass:
                        handoff="traceback"
                        final=generate("32b",backend.traceback(public,final),repair=True)
                        public=backend.public(task,final)
                else:
                    final=generate("8b")
                    public=backend.public(task,final)
                    first_public=public.passed
                    kept=public.full_pass
                    if not kept:
                        escalated=True
                        handoff="raw" if arm=="warm_raw" else ("traceback" if 3<=public.passed<=5 else "clean")
                        suffix=(backend.raw(public,final) if handoff=="raw" else
                                backend.traceback(public,final) if handoff=="traceback" else "")
                        final=generate("32b",suffix)
                        public=backend.public(task,final)
                elapsed=(sum(call.seconds for seq in calls.values() for call in seq) if dry_run else monotonic()-start)
                if public.total!=6 or not 0<=public.passed<=6:
                    raise ValueError("Expected six public cases")
                row=dict(task_id=task.name, seed=seed, arm=arm, concurrency=1, dry_run=dry_run, temperature=TEMP,
                         first_public_passed=first_public, public_passed=public.passed, kept_local=kept, escalated=escalated,
                         handoff=handoff, wall_s=elapsed, prompt_tokens=0, completion_tokens=0, cost_usd=0.)
                for tier,records in calls.items():
                    p,c,o=(sum(getattr(r,k) for r in records) for k in ("prompt","cached","completion"))
                    pi,pc,po=RATES[tier]
                    row.update({f"{tier}_calls":len(records),f"{tier}_active_s":sum(r.seconds for r in records),
                                f"{tier}_prompt_tokens":p,f"{tier}_cached_tokens":c,f"{tier}_completion_tokens":o})
                    row["prompt_tokens"]+=p
                    row["completion_tokens"]+=o
                    row["cost_usd"]+=((p-c)*pi+c*pc+o*po)/1e6
                pending.append((task,final,row))

    # All final candidates are immutable by policy at this point. Raw text is not written.
    for task,final,row in pending:
        hidden=backend.hidden(task,final)
        if hidden.total!=10 or not 0<=hidden.passed<=10:
            raise ValueError("Expected ten hidden cases")
        row["hidden_passed"]=hidden.passed
        row["local_false_accept"]=bool(row["kept_local"] and not hidden.full_pass)
    return [r for _,_,r in pending]


class DryBackend:
    """Explicitly scripted routing-only fixture. No model, Docker, generated-code execution, or evidence."""
    def generate(self,tier,task,suffix,seed,repair=False):
        # Two tasks exercise local acceptance, direct repair, and two forms of escalation.
        if tier=="8b":
            answer="accept" if task.name==SMOKE[0] else "partial"
        else:
            answer="repair" if repair or suffix else "dense"
        return Call(answer,8190,8176,24,.01)

    def public(self,task,text):
        from types import SimpleNamespace
        count={"accept":6,"partial":4,"dense":3,"repair":6}[text]
        if text=="dense" and task.name==SMOKE[0]:
            count=6
        return SimpleNamespace(total=6,passed=count,full_pass=count==6)

    def hidden(self,task,text):
        from types import SimpleNamespace
        count={"accept":9,"partial":4,"dense":7,"repair":10}[text]
        return SimpleNamespace(total=10,passed=count,full_pass=count==10)

    def traceback(self,verdict,text): return "synthetic public failure"
    def raw(self,verdict,text): return "synthetic raw handoff"


class GradedDryBackend(DryBackend):
    """Scripted solutions through the actual isolated six- and ten-case graders."""
    def __init__(self):
        from benchmarks.coding_verifier import isolation_preflight
        isolation_preflight()

    def generate(self,tier,task,suffix,seed,repair=False):
        from dataclasses import replace
        call=super().generate(tier,task,suffix,seed,repair)
        output=task.reference
        if call.text=="accept":
            output=output.replace("    out = []", "    if any(a < 0 for a,b in intervals): return []\n    out = []",1)
        elif call.text in ("partial","dense") and task.name==SMOKE[1]:
            output=output.replace('    if len(out)!=len(d): raise ValueError("cycle")',
                                  '    if len(out)!=len(d): return out',1)
        return replace(call,text=output)

    def public(self,task,text):
        from benchmarks.coding_verifier import extract,verify
        return verify(task,extract(text))

    def hidden(self,task,text):
        from benchmarks.coding_tasks_p3 import hidden_task
        from benchmarks.coding_verifier import extract,verify
        return verify(hidden_task(task),extract(text))

    def traceback(self,verdict,text):
        failures=[n for n,v in sorted(verdict.tests.items()) if v["status"]!="passed"]
        return "Failing public tests: " + ", ".join(failures)

    def raw(self,verdict,text):
        return "\nPrevious draft:\n"+text+"\nPublic verifier:\n"+verdict.output


class LiveBackend:
    def __init__(self,args):
        import mlx.core as mx
        from benchmarks.coding_verifier import isolation_preflight
        from experiments.paper3.exp_e2_8b_to_32b_runtime import DenseTier,preflight
        from runtime.escalator import Upstream
        isolation_preflight()
        self.mx=mx
        self.d=DenseTier(args.reviewer_cache,args.dense_snapshot)
        from benchmarks.coding_tasks_p3 import TASKS
        proof=self.d.check(TASKS[0])
        if proof["repeated_logits_sha256"]!=self.d.reviewer_provenance["logits_sha256"]:
            raise ValueError("live dense rollback proof does not match reviewer provenance")
        class SeededUpstream(Upstream):
            # The archived 8B client remains byte-for-byte unchanged.
            v2_seed=None
            def _request(self,path,body=None):
                if path=="/completions" and self.v2_seed is not None:
                    body={**body, "seed":self.v2_seed, "temperature":TEMP}
                return super()._request(path,body)
        self.up=SeededUpstream(args.small_url,args.small_model,os.getenv("SMALL_API_KEY"),RATES["8b"],llama=True)
        preflight(self.up,self.d,1)  # explicitly dedicated slot only

    def generate(self,tier,task,suffix,seed,repair=False):
        from experiments.paper3.exp_b_escalation_mlx import encode
        from experiments.paper3.exp_e2_8b_to_32b_runtime import body
        start=monotonic()
        d=self.d
        if tier=="8b":
            assert not suffix and not repair
            tokens=d.prefix+encode(d.small_tok,body(task))+d.small_tail
            self.up.v2_seed=seed
            try:
                out=self.up.generate(tokens,CAP,0)
            finally:
                self.up.v2_seed=None
            u=out["usage"]
            if u["prompt_tokens"]!=len(tokens) or u["cached_tokens"] is None or u["cached_tokens"] < .95*PREFIX:
                raise ValueError("8B task token/cache receipt mismatch")
            return Call(out["text"],u["prompt_tokens"],u["cached_tokens"],u["completion_tokens"],monotonic()-start)
        mx=self.mx
        try:
            n=d.append(task,suffix)
            # A separate seed stream for the repair, matched initial draws across both direct arms.
            key=mx.random.key(seed+(100000 if repair else 0))
            ids=[]
            billed=0
            for _ in range(CAP):
                key,sub=mx.random.split(key)
                token=mx.random.categorical(d.s.logits/TEMP,key=sub).item()
                billed+=1
                if token in d.tok.eos_token_ids:
                    break
                ids.append(token)
                d.s._forward([token])
            text=d.tok.decode(ids,skip_special_tokens=True)
        finally:
            d.reset()
        return Call(text,PREFIX+len(d.task_ids[task.name])+len(d.large_tail)+n,PREFIX,billed,monotonic()-start)

    def public(self,task,text):
        from benchmarks.coding_verifier import extract,verify
        return verify(task,extract(text))

    def hidden(self,task,text):
        from benchmarks.coding_tasks_p3 import hidden_task
        from benchmarks.coding_verifier import extract,verify
        return verify(hidden_task(task),extract(text))

    def traceback(self,verdict,text):
        from experiments.paper3.exp_b_escalation_mlx import encode
        from experiments.paper3.exp_d_dense32b_mlx import rich_stub
        out=rich_stub(self.d.tok,verdict,text)
        if len(encode(self.d.tok,out))>300:
            raise ValueError("Traceback handoff exceeds shared cap")
        return out

    def raw(self,verdict,text):
        from experiments.paper3.exp_b_escalation_mlx import clean_output
        return "\nPrevious 8B attempt and public pytest output:\n"+text+"\n\n"+clean_output(verdict.output)+"\nCorrect the implementation.\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--smoke",action="store_true",help="two-task dry run unless --live is explicit")
    p.add_argument("--real-verifier",action="store_true",help="with --smoke, grade scripted drafts in offline Docker")
    p.add_argument("--dry-run",action="store_true",help="run routing with synthetic receipts instead of inference")
    p.add_argument("--live",action="store_true")
    p.add_argument("--reviewer-cache",type=Path)
    p.add_argument("--dense-snapshot",type=Path)
    p.add_argument("--small-url")
    p.add_argument("--small-model",default="qwen3-8b-q4km")
    p.add_argument("--dedicated-small-endpoint",action="store_true")
    args=p.parse_args()
    if not 1<=args.seeds<=3:
        p.error("--seeds is a count 1..3, corresponding to 42, 43, 44")
    if args.real_verifier and (not args.smoke or args.live):
        p.error("--real-verifier requires scripted --smoke")
    if args.live and (args.dry_run or not (args.reviewer_cache and args.small_url and args.dedicated_small_endpoint)):
        p.error("live requires --reviewer-cache, --small-url and --dedicated-small-endpoint; not --dry-run")
    if not (args.live or args.smoke or args.dry_run):
        p.error("select --smoke, --dry-run or --live")
    from benchmarks.coding_tasks_p3 import TASKS
    tasks=[t for t in TASKS if not args.smoke or t.name in SMOKE]
    path=args.output.resolve()
    if path.suffix!=".jsonl" or path.is_relative_to(Path(__file__).resolve().parents[2]/"evidence") or path.is_relative_to(Path(__file__).resolve().parents[2]/"results"):
        p.error("new scratch .jsonl required outside archived evidence")
    if path.exists():
        p.error("report already exists")
    backend=LiveBackend(args) if args.live else GradedDryBackend() if args.real_verifier else DryBackend()
    rows=run_policies(tasks,list(range(42,42+args.seeds)),backend,dry_run=not args.live)
    for row in rows:
        row["verifier_mode"]="isolated_pytest" if args.live or args.real_verifier else "scripted"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
    print(f"{len(rows)} {'live' if args.live else 'synthetic dry-run'} rows: {path}")


if __name__=="__main__":
    main()
