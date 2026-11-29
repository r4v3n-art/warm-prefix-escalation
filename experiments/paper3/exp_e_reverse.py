"""Run on the CUDA host. The 4B tier and routing live here; dense 32B and offline pytest live on the Mac."""
import argparse
import asyncio
from hashlib import sha256
import json
from math import isfinite, nextafter, inf, ceil
from pathlib import Path
from statistics import mean
from time import monotonic
from urllib.request import Request, urlopen
import fcntl

from runtime.telemetry import Sampler, gpu_reader, integrate

ARMS=("small_only","large_only","warm_naive","hybrid_escalate")


def hash_ids(ids):
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def request(base,path,d=None):
    data=None if d is None else json.dumps(d).encode()
    return urlopen(Request(base+path,data,{"Content-Type":"application/json"}),timeout=240)


def get(base,path,d=None):
    with request(base,path,d) as r:
        return json.load(r)


def events(base,path,body):
    with request(base,path,body) as r:
        for line in r:
            if line.startswith(b"data:"):
                payload=line[5:].strip()
                if payload!=b"[DONE]":
                    yield json.loads(payload)


def native(base,prompt,*,slot=0,cap=1024,tau=None):
    body=dict(prompt=prompt,n_predict=cap,temperature=0.,seed=3107,
              stream=True,cache_prompt=True,id_slot=slot,n_probs=2,post_sampling_probs=False,
              repeat_penalty=1.,return_tokens=True,stop=["<|im_end|>","<|endoftext|>"])
    text,ids,margins,gaps=[],[],[],[]
    start=monotonic()
    first=last=stop=None
    abort=None
    it=events(base,"/completion",body)
    try:
        for x in it:
            if "error" in x:
                raise RuntimeError(str(x["error"]))
            stamp=monotonic()
            tokens=x.get("tokens",[])
            ids.extend(tokens or [])
            if x.get("content"):
                text.append(x["content"])
                if first is None: first=stamp
                if last is not None: gaps.append((stamp-last)*1000)
                last=stamp
            # Native pre-sampler logprobs: log p1 - log p2 equals logit margin.
            if not x.get("stop"):
                for q in x.get("completion_probabilities", x.get("probs",[])):
                    top=q.get("top_logprobs",[])
                    if len(margins)>=64:
                        break
                    if len(top)>=2:
                        vals=sorted((float(t["logprob"]) for t in top),reverse=True)
                        delta=vals[0]-vals[1]
                        if not isfinite(delta):
                            raise RuntimeError("Non-finite pre-sampling margin")
                        margins.append(delta)
                        if tau is not None and len(margins)>=32 and mean(margins[-32:])<tau:
                            abort=len(margins)
                            break
                if abort is not None:
                    break
            if x.get("stop"):
                stop=x
                break
    finally:
        it.close()
    end=monotonic()
    if not abort and stop is None:
        raise RuntimeError("Incomplete 4B stream")
    if cap>=64 and len(ids)>=64 and len(margins)<64 and not abort:
        raise RuntimeError(f"4B endpoint did not expose 64 pre-sampling margins (got {len(margins)})")
    return dict(text="".join(text),ids_sha256=hash_ids(ids),n_ids=len(ids),margins=margins,
                abort_token_pos=abort,window=[start,end],ttft_ms=None if first is None else (first-start)*1000,
                gap_ms=gaps,server=None if stop is None else stop.get("timings"),
                cache_n=None if stop is None else (stop.get("timings") or {}).get("cache_n"))


def dense(base,task,arm,draft="",verdict=None):
    start=monotonic()
    first=last=None
    parts,gaps=[],[]
    done=None
    for x in events(base,"/dense",dict(task=task,arm=arm,raw=draft,verdict=verdict)):
        current=monotonic()
        if x.get("error"): raise RuntimeError(x["error"])
        if x.get("text"):
            parts.append(x["text"])
            if first is None: first=current
            if last is not None: gaps.append((current-last)*1000)
            last=current
        if x.get("done"): done=x
    if done is None: raise RuntimeError("Incomplete dense stream")
    return dict(done,text="".join(parts),window=[start,monotonic()],gap_ms=gaps,
                ttft_ms=None if first is None else (first-start)*1000)


def min_margin(m):
    return min((mean(m[i:i+32]) for i in range(len(m)-31)),default=inf)


def abort_at(m,tau):
    return next((i+32 for i in range(len(m)-31) if mean(m[i:i+32])<tau),None)


def calibrate(tasks,rows,folds):
    mt={t["name"]:t for t in tasks}
    row={r["task"]:r for r in rows}
    # Exact generated-token/grade parity is necessary, but also verify every frozen gate decision.
    parity=sum((r["small"]["ids_sha256"],r["verdict"]["passed"],
                abort_at(r["small"]["margins"],mt[r["task"]]["tau"]))==
               (mt[r["task"]]["ids_sha256"],mt[r["task"]]["tests_passed"],mt[r["task"]]["abort_token_pos"])
               for r in rows)
    if parity==len(tasks):
        return {t["name"]:t["tau"] for t in tasks}, dict(mode="frozen_transfer",parity=parity)
    thresholds, audit={},{}
    for f in folds:
        valid=f["train_tasks"]
        x=[(min_margin(row[t]["small"]["margins"]),2*row[t]["verdict"]["passed"]<row[t]["verdict"]["total"]) for t in valid]
        npos=sum(y for _,y in x)
        nneg=len(x)-npos
        if not npos or not nneg:
            raise RuntimeError(f"Cannot fit margin threshold in fold {f['fold']}: degenerate training labels")
        candidates = [0.] + [nextafter(a,inf) for a,_ in x if isfinite(a)]
        def counts(t):
            return sum(y and a<t for a,y in x),sum(not y and a<t for a,y in x)
        tau=max((t for t in candidates if counts(t)[1]*5<=nneg),
                key=lambda t:(counts(t)[0],-counts(t)[1],-t))
        audit[str(f["fold"])]=dict(tau=tau,train_positive=npos,train_negative=nneg,tp_fp=counts(tau),
                                  held_out=f["held_out_tasks"])
        thresholds.update({t:tau for t in f["held_out_tasks"]})
    return thresholds,dict(mode="refit_backend_oof",parity=parity,folds=audit)


def save(p,d):
    tmp=p.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(d,f,indent=2,allow_nan=False)
        f.write("\n")
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(p)


def receipt_resources(rows, loc, up):
    for key,samples in (("small",loc),("dense",up)):
        for r in rows:
            r[key+"_s"]=0.
            r[key+"_gbs"]=0.
            r[key+"_j"]=0.
        sel=[r for r in rows if r[key] is not None]
        times=[r[key]["window"] for r in sel]
        for field,col in (("gb","gbs"),("watts","j")):
            for r,(value,dur) in zip(sel,integrate(samples,times,field)):
                r[key+"_s"]=dur
                r[key+"_"+col]=value


def print_report(data,path):
    rows=data["results"]
    out=["# Reverse Experiment E",
         "",
         "Qwen3-4B Q4_K_M on the CUDA host → Qwen3-32B-4bit on M4 Max. The 32B endpoint executes from its own verified disk warm cache; the 4B stream is cancelled early when the gate fires. llama-server reuses the static prefix on the next request, not cross-model KV state.",
         "",
         "4B model provenance: `"+data["small_provenance"].replace("\n"," / ")+"`.",
         "Gate: "+data["gate"]["mode"]+"; exact first-attempt hash/score/gate parity with prior Mac MLX: "+str(data["gate"]["parity"])+"/40.",
         "The accelerator change also changes quantization/backend. When parity fails, cutoffs are recalibrated in the original training folds only, and applied to their held-out tasks. Concurrency is an admission limit; the 32B MLX server serializes generation. P95 ITL observes visible SSE chunks. Device integrals are gross measured occupancy shared across overlapping requests, not kernel counters. Mac energy is null when package power is unavailable.",
         ""]
    for c in (1,4):
        out.extend([f"## Concurrency {c}","",
                    "| Arm | Solves | Tests | Aborted | Escalated | Mean s | P95 dense TTFT ms | P95 dense ITL ms | Tasks/min | the CUDA host GB·s | Mac GB·s | the CUDA host GPU·s | Mac GPU·s | the CUDA host J | Mac J | Est. $/1k |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for a in ARMS:
            rs=[r for r in rows if r["arm"]==a and r["c"]==(1 if a=="small_only" else c)]
            if not rs: continue
            ds=[r["dense"] for r in rs if r["dense"]]
            def p95(x): return None if not x else sorted(x)[ceil(.95*len(x))-1]
            def avg(k): return mean(r[k] for r in rs) if all(r.get(k) is not None for r in rs) else None
            def num(v): return "n/a" if v is None else f"{v:.3f}"
            vals=[mean(r["wall_s"] for r in rs),
                  p95([d["ttft_ms"] for d in ds if d["ttft_ms"] is not None]),
                  p95([g for d in ds for g in d["gap_ms"]]),
                  60*len(rs)/sum({r["batch"]:r["batch_s"] for r in rs}.values()),
                  avg("small_gbs"),avg("dense_gbs"),avg("small_s"),avg("dense_s"),avg("small_j"),avg("dense_j"),1000*mean(r["api_equivalent_usd"] for r in rs)]
            out.append(f"| {a} | {sum(r['verdict']['full_pass'] for r in rs)}/{len(rs)} | {sum(r['verdict']['passed'] for r in rs)}/{6*len(rs)} | {sum(bool(r.get('aborted')) for r in rs)} | {sum(bool(r['escalated']) for r in rs)} | "+" | ".join(map(num,vals))+" |")
        out.append("")
    out.append("JSON SHA-256: `"+sha256(path.read_bytes()).hexdigest()+"`")
    path.with_suffix(".md").write_text("\n".join(out)+"\n")
    print("\n".join(out),flush=True)


async def main(args):
    sm,mac=args.small,args.mac
    manifest=get(mac,"/manifest")
    tasks=manifest["tasks"]
    pfx,end=manifest["prefix"],manifest["tail"]
    assert len(tasks)==40 and len(pfx)==8176
    meta={k:v for k,v in manifest.items() if k not in ("prefix","tail")}
    meta["prefix_sha256"]=hash_ids(pfx)
    meta["small_provenance"]=args.provenance
    data=dict(meta,calibration=[],smoke=[],results=[])
    path=args.output
    if path.exists():
        data=json.loads(path.read_text())
        assert all(data[k]==v for k,v in meta.items())
    probe_task=tasks[0]
    probe=pfx+probe_task["prompt"]+end
    get(sm,"/slots/0?action=erase",{})
    cold=native(sm,probe,cap=1)
    warm=native(sm,probe,cap=1)
    if not(cold["cache_n"]==0 and warm["cache_n"] is not None and warm["cache_n"]>.95*len(pfx)
           and cold["ids_sha256"]==warm["ids_sha256"]):
        raise RuntimeError(f"4B cache test failed: {cold}, {warm}")
    m0,m1=[dense(mac,probe_task["name"],"probe") for _ in range(2)]
    assert m0["ids_sha256"]==m1["ids_sha256"] and m0["cached_tokens"]==m1["cached_tokens"]==8176
    data["preflight"] = dict(small_cold=cold["cache_n"],small_warm=warm["cache_n"],dense_warm=8176)
    print("Verified independent 4B and dense warm caches:",data["preflight"],flush=True)
    read_s= gpu_reader(args.small_telemetry)
    read_d= gpu_reader(mac+"/gpu")

    async def attempt(t,arm,c,slot,tau):
        task=t["name"]
        start=monotonic()
        s=d=v=None
        esc=False
        if arm!="large_only":
            s=await asyncio.to_thread(native,sm,pfx+t["prompt"]+end,slot=slot,
                                      tau=tau if arm=="hybrid_escalate" else None)
            if s["abort_token_pos"] is None:
                v=await asyncio.to_thread(get,mac,"/grade",dict(task=task,raw=s["text"]))
            esc=arm!="small_only" and (v is None or not v["full_pass"])
        if arm=="large_only" or esc:
            d=await asyncio.to_thread(dense,mac,task,arm,s["text"] if s else "",v)
            score=await asyncio.to_thread(get,mac,"/grade",dict(task=task,raw=d["text"]))
        else:
            score=v
        usd=0. if d is None else ((d["prompt_tokens"]-d["cached_tokens"])+.1*d["cached_tokens"]+
                                    3*d["completion_tokens"])/1e6
        return dict(task=task,arm=arm,c=c,small=s,dense=d,verdict=score,small_verdict=v,
                    aborted=s["abort_token_pos"] if s else None,tau=tau,escalated=esc,
                    wall_s=monotonic()-start,api_equivalent_usd=usd)

    async def batches(dest,chosen,arm,c,taus=None):
        prior={(r["task"],r["arm"],r["c"]) for r in dest}
        queue=[t for t in chosen if (t["name"],arm,c) not in prior]
        if queue and arm!="large_only":
            for j in range(c):
                await asyncio.to_thread(native,sm,pfx,slot=j,cap=1)
        for i in range(0,len(queue),c):
            batch=queue[i:i+c]
            with Sampler(read_s) as ls, Sampler(read_d) as ds:
                now=monotonic()
                values=await asyncio.gather(*(attempt(t,arm,c,j,taus[t["name"]] if taus else None)
                                              for j,t in enumerate(batch)))
                elapsed=monotonic()-now
                await asyncio.sleep(.105)
            receipt_resources(values,ls.samples,ds.samples)
            for r in values:
                r.update(batch=f"{arm}/{c}/{batch[0]['name']}",batch_s=elapsed)
                print(arm,c,r["task"],r["verdict"]["passed"],"abort",r["aborted"],flush=True)
            dest.extend(values)
            save(path,data)

    # Quick smoke uses completed 4B preflight cases from each outcome class if available.
    # Full baseline then provides exact MLX parity check and strictly out-of-fold backend calibration.
    quick=["interval-merger","lru-ttl","token-bucket"]
    starter=[t for t in tasks if t["name"] in quick]
    await batches(data["calibration"],starter,"small_only",1)
    await batches(data["calibration"],tasks,"small_only",1)
    taus,gate=calibrate(tasks,data["calibration"],manifest["fold_thresholds"])
    data.update(gate=gate,thresholds=taus)
    vals={r["task"]:r["verdict"]["passed"] for r in data["calibration"]}
    selected=[]
    for pred in (lambda n:n==6,lambda n:3<=n<=5,lambda n:n<=2):
        t=next((t for t in starter+tasks if pred(vals[t["name"]])),None)
        if t is None: raise RuntimeError("Missing an outcome class for the three-case smoke test")
        selected.append(t)
    for arm in ARMS[1:]:
        await batches(data["smoke"],selected,arm,1,taus)
    print("Three-case live smoke passed:",[t["name"] for t in selected],gate["mode"],flush=True)
    # Live smoke data doubles as identical one-concurrency trials so never repeat settled measurements.
    data["results"]=[r for r in data["results"] if r["arm"]!="small_only"]+data["calibration"]
    keys={(r["task"],r["arm"],r["c"]) for r in data["results"]}
    data["results"].extend(r for r in data["smoke"] if (r["task"],r["arm"],r["c"]) not in keys)
    save(path,data)
    for c in (1,4):
        for arm in ARMS[1:]:
            await batches(data["results"],tasks,arm,c,taus)
    assert len({(r["task"],r["arm"],r["c"]) for r in data["results"]})==len(data["results"])==280
    print_report(data,path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--small",default="http://127.0.0.1:8010")
    p.add_argument("--small-telemetry",default="http://127.0.0.1:8011/gpu")
    p.add_argument("--mac",default="http://127.0.0.1:18010")
    p.add_argument("--provenance",required=True)
    p.add_argument("--output",type=Path,default=Path("exp_e_reverse.json"))
    args=p.parse_args()
    with args.output.with_suffix(".lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(main(args))
