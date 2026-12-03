"""E2: remote 8B CUDA → local warm dense 32B MLX, verifier-only routing."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
from time import monotonic

import mlx.core as mx
import numpy as np
from mlx_lm import load

from benchmarks.coding_tasks_p3 import TASKS, TIERS
from benchmarks.coding_verifier import extract, isolation_preflight, verify
from benchmarks.mlx_scale_pilot import id_hash
from experiments.paper3.exp_b_escalation_mlx import (
    INSTRUCTION, clean_output, decode, encode, frames, repository_notes, spec, state_for,
)
from experiments.paper3.exp_b_v2_handoff_mlx import ROOT, sha
from experiments.paper3.exp_c_closed_loop_mlx import atomic_text, save
from experiments.paper3.exp_d_dense32b_mlx import (
    C_SHA, DENSE_MODEL, DENSE_REV, rich_stub, snapshot,
)
from runtime.escalator import Upstream
from runtime.telemetry import Sampler, estimated_cost, gpu_reader, integrate

DENSE_SHA="87dbddf4a556625f4a78590d1476d3d9bf9e47194b78ec77f942f3815ed2ac65"
OUTPUT=ROOT/"exp_e2_8b_to_32b_runtime.json"
ARMS=("small_only","large_only","warm_naive","hybrid_escalate")


def body(task):
    return spec(task)+INSTRUCTION


class DenseTier:
    def __init__(self, reviewer_cache=None, model_path=None):
        from importlib.metadata import version
        from mlx_lm.utils import load_tokenizer
        self.reviewer_provenance = None
        if reviewer_cache is None:
            self.path=ROOT/"large32b-warm.safetensors"
            assert sha(self.path)==DENSE_SHA, "Dense warm cache bytes changed"
            self.model,self.tok=load(snapshot(DENSE_MODEL,DENSE_REV))
            s_path=snapshot("mlx-community/Qwen3-4B-4bit", "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25")
            self.small_tok=load_tokenizer(s_path)
            notes=self.small_tok.decode(encode(self.small_tok,repository_notes())[:8168])
            self.prefix,self.small_tail=frames(self.small_tok,notes)
            p,self.large_tail=frames(self.tok,notes)
            assert p==self.prefix and len(p)==8176
            self.meta=dict(model=DENSE_MODEL,revision=DENSE_REV,prefix_sha256=id_hash(p),
                           mlx=version("mlx"),mlx_lm=version("mlx-lm"))
            self.cache_sha256=DENSE_SHA
        else:
            from experiments.paper3.bootstrap_dense_cache import cache_meta, dense_snapshot, prefix_for, reviewer_receipt
            self.path=reviewer_cache
            model_path=dense_snapshot(model_path)
            self.reviewer_provenance=reviewer_receipt(self.path,model_path/"config.json")
            self.model,self.tok=load(model_path)
            if self.model.model_type!="qwen3" or len(self.model.model.layers)!=64:
                raise ValueError("unexpected dense architecture")
            self.small_tok=self.tok
            self.prefix,self.large_tail=prefix_for(self.tok)
            self.small_tail=self.large_tail
            self.meta=cache_meta()
            self.cache_sha256=self.reviewer_provenance["cache_sha256"]
        self.s,self.initial_cache_load_ms=state_for(self.model,self.prefix,self.path,self.meta)
        self.checkpoint=self.s.checkpoint()
        assert self.checkpoint==8176
        self.task_ids={t.name:encode(self.tok,body(t)) for t in TASKS}

    def refresh(self):
        # A C2 trim does not necessarily shrink backing arrays. Reset the dense
        # allocation high-water mark between arms, outside request timing.
        del self.s
        mx.clear_cache()
        self.s, load_ms = state_for(self.model,self.prefix,self.path,self.meta)
        assert self.s.checkpoint()==self.checkpoint
        return load_ms

    def append(self,task,suffix):
        self.s.prefill_span("task",self.task_ids[task.name],"spec") # isolated request suffix
        suffix_ids=encode(self.tok,suffix)
        self.s.prefill_span("answer",suffix_ids+self.large_tail,"stub" if suffix else "exploration")
        return len(suffix_ids)

    def reset(self):
        t=monotonic()
        self.s.rollback_to(self.checkpoint)
        mx.synchronize()
        assert self.s.checkpoint()==len(self.prefix) and self.s.ids==self.prefix
        return (monotonic()-t)*1000

    def check(self,task):
        self.append(task,"")
        x=np.asarray(self.s.logits).copy()
        # Append a real generated token before rolling back.
        self.s._forward([mx.argmax(self.s.logits).item()])
        first=self.reset()
        self.append(task,"")
        y=np.asarray(self.s.logits).copy()
        assert x.tobytes()==y.tobytes(), f"Rollback corrupted {task.name} query logits"
        self.reset()
        return dict(cache_load_ms=self.initial_cache_load_ms,rollback_ms=first,
                    checkpoint=self.checkpoint,repeated_logits_sha256=sha256(x.tobytes()).hexdigest())

    def generate(self,task,arm,small_text=None,verdict=None):
        mx.reset_peak_memory()
        start=monotonic()
        suffix=""
        kind="clean_warm"
        if arm=="warm_naive":
            suffix=("\nPrevious 8B attempt and raw pytest output:\n"+small_text+
                    "\n\n$ pytest -q --tb=short test_solution.py\n"+
                    clean_output(verdict.output or f"Verifier status: {verdict.status}")+
                    "\nCorrect the implementation.\n")
            kind="raw"
        elif arm=="hybrid_escalate" and 2*verdict.passed>=verdict.total:
            suffix=rich_stub(self.tok,verdict,small_text)
            kind="traceback"
        try:
            n=self.append(task,suffix)
            assert kind!="traceback" or n<=300
            prefilled=monotonic()
            ids,_=decode(self.s,self.tok,1024)
            decoded=monotonic()
            text=self.tok.decode(ids,skip_special_tokens=True)
            peak=mx.get_peak_memory()/1e9
        finally:
            reset_ms=self.reset()
        return dict(window=[start,monotonic()],text=text,ids_sha256=id_hash(ids),
                    handoff_kind=kind,suffix_sha256=sha256(suffix.encode()).hexdigest(),
                    handoff_tokens=n,prefill_tokens=len(self.task_ids[task.name])+len(self.large_tail)+n,
                    cached_tokens=self.checkpoint,completion_tokens=len(ids),
                    prefill_ms=(prefilled-start)*1000,decode_ms=(decoded-prefilled)*1000,
                    rollback_ms=reset_ms,peak_gb=peak)


def preflight(up,dense,slots):
    from mlx_lm.utils import load_tokenizer
    tok=getattr(dense,"small_tok",None)
    if tok is None:
        tok=load_tokenizer(snapshot("mlx-community/Qwen3-4B-4bit","4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25"))
    assert up.tokenize(tok.decode(dense.prefix,skip_special_tokens=False))==dense.prefix
    p=dense.prefix+encode(tok,body(TASKS[0]))+dense.small_tail
    root=Upstream(up.url.removesuffix("/v1"),up.model)
    root.headers=up.headers
    out=[]
    for j in range(slots):
        with root._request(f"/slots/{j}?action=erase",{}) as r:
            r.read()
        a,b=(up.generate(p,1,j)["usage"] for _ in range(2))
        if not (a["cached_tokens"]==0 and b["cached_tokens"] is not None and b["cached_tokens"]>.95*8176
                and a["prompt_tokens"]==b["prompt_tokens"]==len(p)):
            raise RuntimeError(f"Cold/warm preflight failed on 8B slot {j}: {a}; {b}")
        out.append(dict(slot=j,cold=a,warm=b))
    return out


def integrate_batch(rows,small_samples,dense_samples):
    for key,samples in (("small",small_samples),("large",dense_samples)):
        for r in rows:
            r.update({f"{key}_s":0.,f"{key}_gbs":0.,f"{key}_j":0.})
        sel=[r for r in rows if r[key]]
        times=[r[key]["window"] for r in sel]
        for field,units in (("gb","gbs"),("watts","j")) if key=="small" else (("gb","gbs"),):
            for r,(val,dur) in zip(sel,integrate(samples,times,field)):
                r[key+"_s"]=dur
                r[key+"_"+units]=val
    for r in rows:
        a,b=r["small_gbs"],r["large_gbs"]
        r["total_gbs"]=a+b if a is not None and b is not None else None


def render(data,digest):
    rows=data["rows"]
    out=["# Paper 3 / Experiment E2","",
         "the CUDA host Qwen3-8B Q4_K_M → Mac MLX dense Qwen3-32B-4bit. "
         "The 32B prefix is resident within each arm and C2-trimmed back to 8,176 after each request. Backing buffers are refreshed between arms outside trial timing. "
         "There is no early-abort gate. MLX inference is serialized; the 8B endpoint can batch parallel requests. "
         "Latency and throughput include isolated pytest. Device GB·s and small-tier GPU·s are integrated request-window "
         "occupancy, with overlapping 8B requests attributed equally rather than double-counted. "
         "Large prefill/active statistics are conditional on using 32B; peak is the maximum measured MLX allocation. "
         "Dollar values are token-rate equivalents, not actual charges.",""]
    def f(x): return "n/a" if x is None else f"{x:.3f}"
    def avg(xs): return mean(xs) if xs and None not in xs else None
    from math import ceil
    for c in data["concurrency"]:
        group={a:[r for r in rows if r["c"]==c and r["arm"]==a] for a in ARMS}
        out+= [f"## Concurrency {c}","",
                "| Arm | Solves | Tests | Esc. | Mean s | Tasks/min | 8B P95 TTFT ms | 32B active s | 32B prefill ms | 32B prefill tokens | 32B peak GB |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm,rs in group.items():
            sm=[r["small"] for r in rs if r["small"]]
            lg=[r["large"] for r in rs if r["large"]]
            lat=sorted(x["ttft_ms"] for x in sm if x["ttft_ms"] is not None)
            batch=sum({r["batch"]:r["batch_s"] for r in rs}.values())
            v=[avg([r["wall_s"] for r in rs]),60*len(rs)/batch,lat[ceil(.95*len(lat))-1] if lat else None,
               avg([e["window"][1]-e["window"][0] for e in lg]),avg([e["prefill_ms"] for e in lg]),
               avg([e["prefill_tokens"] for e in lg]),max([e["peak_gb"] for e in lg],default=None)]
            out.append(f"| {arm} | {sum(r['passed_all'] for r in rs)}/{len(rs)} | {sum(r['tests_passed'] for r in rs)}/{6*len(rs)} | {sum(r['escalated'] for r in rs)} | "+" | ".join(map(f,v))+" |")
        out+=["","| Arm | 8B GPU·s | 8B GB·s | 8B J | 32B GB·s | Total GB·s | Est. $/1k | Peak 8B overlap |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm,rs in group.items():
            v=[avg([r[k] for r in rs]) for k in ("small_s","small_gbs","small_j","large_gbs","total_gbs","usd")]
            if v[-1] is not None: v[-1]*=1000
            out.append(f"| {arm} | "+" | ".join(map(f,v))+f" | {max(r['peak_small_inflight'] for r in rs)} |")
        m={a:{r["task"]:r for r in group[a]} for a in ARMS}
        names=list(m["small_only"])
        def solved(a,k):return m[a][k]["passed_all"]
        rescued=[k for k in names if not solved("small_only",k) and solved("large_only",k)]
        both=sum(solved("small_only",k) and solved("large_only",k) for k in names)
        so=[k for k in names if solved("small_only",k) and not solved("large_only",k)]
        neither=[k for k in names if not solved("small_only",k) and not solved("large_only",k)]
        out+=["","### Paired solve audit","",
              f"Both **{both}** · 8B only **{len(so)}** · 32B only **{len(rescued)}** · neither **{len(neither)}**.",
              "32B-only: "+(", ".join(rescued) or "none")+".",
              "8B-only: "+(", ".join(so) or "none")+".",""]
        for arm in ARMS[2:]:
            kept=[k for k in rescued if solved(arm,k)]
            added=[k for k in neither if solved(arm,k)]
            lost=[k for k in names if solved("small_only",k) and not solved(arm,k)]
            drift=[k for k in names if m[arm][k]["small"]["text"]!=m["small_only"][k]["small"]["text"]]
            out.append(f"- {arm}: kept {len(kept)}/{len(rescued)} 32B rescues ({', '.join(kept) or 'none'}); "
                       f"added {len(added)} beyond both direct arms ({', '.join(added) or 'none'}); "
                       f"lost {len(lost)} 8B passes ({', '.join(lost) or 'none'}). "
                       f"8B first-output drift vs. direct: {len(drift)}/{len(names)}.")
        out+=["","### Paired latency decomposition","",
              "| Arm | Kept on 8B | Small stage s/task | Avoided direct 32B s/task | Added on escalations s/task | Net vs. direct s/task | 32B lock wait per call s |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in ARMS[2:]:
            rr=group[arm]
            kept=[r for r in rr if not r["escalated"]]
            esc=[r for r in rr if r["escalated"]]
            baseline=m["large_only"]
            N=len(rr)
            small=mean(r["small_stage_s"] if r["escalated"] else r["wall_s"] for r in rr)
            avoid=sum(baseline[r["task"]]["wall_s"] for r in kept)/N
            added=sum(r["wall_s"]-r["small_stage_s"]-baseline[r["task"]]["wall_s"] for r in esc)/N
            net=small-avoid+added
            actual=mean(r["wall_s"]-baseline[r["task"]]["wall_s"] for r in rr)
            assert abs(net-actual)<.020, (arm,c,net,actual)
            out.append(f"| {arm} | {len(kept)}/{N} | {small:.3f} | {avoid:.3f} | {added:.3f} | {actual:+.3f} | "
                       +f(avg([r["large_lock_wait_s"] for r in esc]))+" |")
        out+=["","Avoided wall time uses only the paired direct-32B times of the tasks actually kept on 8B, not the overall mean. "
              "At c=4 this is descriptive: direct and escalation arms queue differently; the last column reports the Mac lock wait separately."]
        out+=["","| Tier | "+" | ".join(ARMS)+" |","|---|"+"---:|"*4]
        for tier in ("legacy","easy","medium","hard"):
            out.append("| "+tier.title()+" | "+" | ".join(
                f"{sum(r['passed_all'] for r in a)}/{len(a)}, {mean(r['wall_s'] for r in a):.2f} s" if a else "n/a"
                for a in [[r for r in group[arm] if r["tier"]==tier] for arm in ARMS])+" |")
        out.append("")
    out.append("JSON SHA-256: `"+digest+"`")
    return "\n".join(out)+"\n"


async def run(args,executor):
    c_doc=ROOT/"exp_c_closed_loop_mlx.json"
    fixtures={t.name:sha256((spec(t)+t.suite+t.reference).encode()).hexdigest() for t in TASKS}
    reviewer=args.reviewer_cache is not None
    if not reviewer:
        assert sha(c_doc)==C_SHA
        frozen=json.loads(c_doc.read_text())
        assert fixtures==frozen["fixtures"]
    isolation_preflight()
    loop=asyncio.get_running_loop()
    d=await loop.run_in_executor(executor,DenseTier,args.reviewer_cache,args.dense_snapshot)
    if not reviewer:
        assert id_hash(d.prefix)==frozen["prefix_sha256"]
    u=Upstream(args.small_url,args.small_model,os.getenv("SMALL_API_KEY"),tuple(args.small_rates),llama=True)
    slots=await asyncio.to_thread(preflight,u,d,max(args.concurrency))
    proof=await loop.run_in_executor(executor,d.check,TASKS[0])
    if reviewer and proof["repeated_logits_sha256"]!=d.reviewer_provenance["logits_sha256"]:
        raise ValueError("E2 live probe did not reproduce bootstrap logits")
    print("Verified cache and rollback",json.dumps(dict(slots=slots,dense=proof)),flush=True)
    tasks=[t for t in TASKS if not args.smoke_task or t.name==args.smoke_task]
    assert tasks
    small_prompts={t.name:d.prefix+encode(d.small_tok,body(t))+d.small_tail for t in tasks}
    if reviewer:
        # Verify actual task frames against the live 8B tokenizer, not only the static prefix.
        for t in tasks:
            tokens=small_prompts[t.name]
            text=d.small_tok.decode(tokens,skip_special_tokens=False)
            if (await asyncio.to_thread(u.tokenize,text))!=tokens:
                raise ValueError(f"reviewer 8B tokenizer disagrees on {t.name}")
    meta=dict(tasks=[t.name for t in tasks],fixtures=fixtures,concurrency=args.concurrency,
              small_model=args.small_model,small_url=args.small_url,small_build=args.small_build,
              dense_rev=DENSE_REV,dense_cache_sha256=d.cache_sha256,source_c=None if reviewer else C_SHA,
              prefix_sha256=id_hash(d.prefix),small_rates=args.small_rates,large_rates=args.large_rates,max_code_tokens=1024)
    if reviewer:
        from benchmarks.coding_verifier import verifier_image
        meta.update(reproduction="reviewer-live-smoke",dense_cache_provenance=d.reviewer_provenance,
                    verifier_image=verifier_image())
    data=dict(meta,rows=[],preflight_sessions=[])
    if args.output.exists():
        data=json.loads(args.output.read_text())
        assert all(data[k]==v for k,v in meta.items()), "Resume protocol drift"
    data["preflight_sessions"].append(dict(slots=slots,dense=proof))
    save(args.output,data)
    data.setdefault("dense_arm_cache_reloads",[])
    rows=data["rows"]
    seen={(r["task"],r["arm"],r["c"]) for r in rows}
    assert len(seen)==len(rows)
    lock=asyncio.Lock()

    async def one(t,arm,c,slot):
        now=monotonic()
        small=large=verdict=None
        usd=0.
        small_stage_s=large_queue_s=0.
        if arm!="large_only":
            small=await asyncio.to_thread(u.generate,small_prompts[t.name],1024,slot)
            assert small["usage"]["prompt_tokens"]==len(small_prompts[t.name])
            cache=small["usage"]["cached_tokens"]
            if cache is None or cache<=.95*8176:
                raise RuntimeError(f"Lost warm static prefix on {t.name}/{arm}/slot {slot}: {cache}")
            usd+=estimated_cost(small["usage"],tuple(args.small_rates))
            verdict=await asyncio.to_thread(verify,t,extract(small["text"]))
            small_stage_s=monotonic()-now
        first=asdict(verdict) if verdict else None
        escalate=arm not in ("small_only","large_only") and not verdict.full_pass
        if arm=="large_only" or escalate:
            queued=monotonic()
            async with lock:
                large_queue_s=monotonic()-queued
                large=await loop.run_in_executor(executor,d.generate,t,arm,
                                                  small["text"] if small else None,verdict)
            usd+=estimated_cost(dict(prompt_tokens=large["cached_tokens"]+large["prefill_tokens"],
                                     cached_tokens=large["cached_tokens"],
                                     completion_tokens=large["completion_tokens"]),tuple(args.large_rates))
            verdict=await asyncio.to_thread(verify,t,extract(large["text"]))
        return dict(task=t.name,tier=TIERS[t.name],arm=arm,c=c,small=small,large=large,
                    small_verdict=first,final_verdict=asdict(verdict),passed_all=verdict.full_pass,
                    tests_passed=verdict.passed,escalated=escalate,wall_s=monotonic()-now,usd=usd,
                    small_stage_s=small_stage_s,large_lock_wait_s=large_queue_s)

    for c in args.concurrency:
        for arm in ARMS:
            pending=[t for t in tasks if (t.name,arm,c) not in seen]
            if pending and arm!="small_only":
                load_ms=await loop.run_in_executor(executor,d.refresh)
                data["dense_arm_cache_reloads"].append(dict(arm=arm,c=c,cache_load_ms=load_ms))
            if pending and arm!="large_only":
                for j in range(c):
                    await asyncio.to_thread(u.generate,d.prefix,1,j)
            for k in range(0,len(pending),c):
                batch=pending[k:k+c]
                with Sampler(gpu_reader(args.small_telemetry_url)) as sm, Sampler(
                        lambda:dict(gb=mx.get_active_memory()/1e9)) as lg:
                    started=monotonic()
                    got=await asyncio.gather(*(one(t,arm,c,j) for j,t in enumerate(batch)))
                    span=monotonic()-started
                    await asyncio.sleep(.105)
                integrate_batch(got,sm.samples,lg.samples)
                windows=[r["small"]["window"] for r in got if r["small"]]
                peak=max((sum(a<=ta<b for a,b in windows) for ta,_ in windows),default=0)
                for r in got:
                    r.update(batch=f"{arm}/{c}/{batch[0].name}",batch_s=span,peak_small_inflight=peak)
                    rows.append(r)
                    print(len(rows),c,arm,r["task"],r["tests_passed"],flush=True)
                save(args.output,data)
    assert len(rows)==len(tasks)*len(args.concurrency)*len(ARMS)
    if reviewer:
        from experiments.paper3.bootstrap_dense_cache import file_sha
        assert file_sha(d.path)==d.cache_sha256
    else:
        assert sha(d.path)==DENSE_SHA and sha(c_doc)==C_SHA
    report=render(data,sha(args.output))
    if reviewer:
        report="Reviewer live smoke using a regenerated cache. This is not an archived E2 result.\n\n"+report
    atomic_text(args.output.with_suffix(".md"),report)
    print(report,flush=True)


def main():
    import sys
    if {"--smoke","--seeds","--dry-run","--live","--real-verifier"}.intersection(
            flag.split("=",1)[0] for flag in sys.argv[1:]):
        from experiments.paper3.exp_e2_v2 import main as main_v2
        return main_v2()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--small-url",required=True)
    p.add_argument("--small-model",default="qwen3-8b-q4km")
    p.add_argument("--small-build",default="unspecified")
    p.add_argument("--small-telemetry-url",required=True)
    p.add_argument("--small-rates",type=float,nargs=3,default=[0.,0.,0.])
    p.add_argument("--large-rates",type=float,nargs=3,default=[1.,.1,3.])
    p.add_argument("--concurrency",default="1,4")
    p.add_argument("--smoke-task", choices=[t.name for t in TASKS])
    p.add_argument("--reviewer-cache", type=Path, help="use a standalone validated reviewer cache")
    p.add_argument("--dense-snapshot", type=Path, help="override path to the local pinned dense snapshot")
    p.add_argument("--dedicated-small-endpoint", action="store_true",
                   help="confirm the 8B endpoint is dedicated; preflight erases its selected slots")
    p.add_argument("--output",type=Path,default=OUTPUT)
    args=p.parse_args()
    args.concurrency=[int(s) for s in args.concurrency.split(",")]
    if not args.concurrency or any(c<1 or c>4 for c in args.concurrency) or len(set(args.concurrency))!=len(args.concurrency):
        p.error("Choose unique concurrency values from 1 to 4")
    if args.smoke_task and args.output==OUTPUT:
        p.error("Smoke requires a separate --output")
    if args.reviewer_cache is not None:
        if not (args.smoke_task and args.concurrency==[1] and args.dedicated_small_endpoint):
            p.error("reviewer mode requires --smoke-task, --concurrency 1 and --dedicated-small-endpoint")
        from experiments.paper3.bootstrap_dense_cache import scratch
        try:
            args.output=scratch(args.output)
            args.reviewer_cache=scratch(args.reviewer_cache)
        except ValueError as error:
            p.error(str(error))
        if args.output.suffix!=".json" or args.output==args.reviewer_cache.with_suffix(".provenance.json"):
            p.error("reviewer mode requires separate scratch .json output")
    elif args.dense_snapshot is not None:
        p.error("--dense-snapshot is only accepted with --reviewer-cache")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.with_suffix(".lock").open("a") as lock, ThreadPoolExecutor(1) as executor:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(run(args,executor))


if __name__=="__main__":
    main()
