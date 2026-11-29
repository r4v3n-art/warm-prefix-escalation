"""Paper 3 / Experiment E: local MLX versus warm upstream, with measured resources."""
import argparse
import asyncio
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from statistics import mean
from time import monotonic
import warnings

from benchmarks.coding_tasks_p3 import TASKS
from benchmarks.mlx_scale_pilot import id_hash, snapshot_path
from mlx_lm.utils import load_tokenizer
from benchmarks.coding_verifier import extract, isolation_preflight, verify
from experiments.paper3.exp_b_escalation_mlx import INSTRUCTION, clean_output, encode, frames, repository_notes, spec
from experiments.paper3.exp_b_v2_handoff_mlx import ROOT, sha
from experiments.paper3.exp_c_closed_loop_mlx import atomic_text, save
from experiments.paper3.exp_d_dense32b_mlx import C_SHA, SMALL_SHA, frozen_thresholds, normalized_trace
from runtime.escalator import LocalUpstreamRuntime, Upstream, Verification
from runtime.telemetry import MacPower, Sampler, estimated_cost, gpu_reader, integrate

ARMS = ("small_only","large_only","warm_naive","hybrid_escalate")
REPORT = ROOT/"exp_e_networked_runtime.json"


def task_prompt(t):
    return spec(t)+INSTRUCTION


def grader(task):
    def grade(raw):
        t = monotonic()
        source = extract(raw)
        v = verify(task,source)
        return Verification(v.passed/v.total,v.full_pass,normalized_trace(v,source or raw),
                            clean_output(v.output or f"Verifier status: {v.status}"),
                            dict(asdict(v),verifier_s=monotonic()-t))
    return grade


def preflight(rt, slots, clear):
    u = rt.upstream
    prompt = rt.prompt(task_prompt(TASKS[0]))
    if u.llama:
        assert u.tokenize(rt.prefix_text)==rt.prefix, "Upstream tokenizer differs on static prefix"
        ids = u.tokenize(prompt)
        assert ids[:8176]==rt.prefix and ids==encode(rt.tok,prompt), "Upstream framed prompt mismatch"
    probes = []
    for slot in range(slots):
        if clear:
            with Upstream(u.url.removesuffix("/v1"), u.model)._request(f"/slots/{slot}?action=erase", {}) as r:
                r.read()
        def probe():
            try:
                before = u.metrics()
            except OSError:
                before = None
            r = u.generate(prompt,1,slot)
            if r["usage"]["cached_tokens"] is None and before:
                after = u.metrics()
                if after and after[1]-before[1]==r["usage"]["prompt_tokens"]:
                    r["usage"].update(cached_tokens=after[0]-before[0],cache_source="vllm_quiet_metrics_delta")
            return r["usage"]
        a,b = probe(),probe()
        if not (a["cached_tokens"]==0 and a["prompt_tokens"]==b["prompt_tokens"] and
                b["cached_tokens"] is not None and b["cached_tokens"]>8176*.95):
            raise RuntimeError(f"Cache preflight failed for slot {slot}: cold={a} warm={b}")
        probes.append(dict(slot=slot,cold=a,warm=b))
    return probes


def measure(rows, local, remote):
    local_rows = [r for r in rows if r["local"]]
    up_rows = [r for r in rows if r["upstream"]]
    for r in rows:
        r.update(local_s=0.,local_gbs=0.,local_j=0.,upstream_gpu_s=0.,
                 upstream_gbs=0.,upstream_j=0.,upstream_prefill_gpu_s=0.,upstream_decode_gpu_s=0.)
    for group, samples, device in ((local_rows,local,"local"),(up_rows,remote,"upstream")):
        windows = [r[device]["window"] for r in group]
        for field, suffix in (("gb","gbs"),("watts","j")):
            for r,(v,s) in zip(group,integrate(samples,windows,field)):
                r[device+"_"+suffix] = v
                r[device+("_s" if device=="local" else "_gpu_s")] = s
                if device=="local" and suffix=="gbs":
                    r["local_avg_gb"] = v/s if v is not None and s else None
    # Separate TTFT and post-first-byte occupancy without counting overlap twice.
    phases = []
    for r in up_rows:
        s,e = r["upstream"]["window"]
        f = r["upstream"]["first_at"] or e
        phases.extend(((s,f),(f,e)))
    for i,(_,dur) in enumerate(integrate(remote,phases,"gb")):
        up_rows[i//2]["upstream_"+("decode" if i%2 else "prefill")+"_gpu_s"] = dur
    for r in rows:
        for unit in ("gbs","j"):
            a,b = (r[k+"_"+unit] for k in ("local","upstream"))
            r["total_"+unit] = None if a is None or b is None else a+b
        r["estimated_usd"] = r["upstream"]["usd"] if r["upstream"] else 0.


def p95(vals):
    if not vals:
        return None
    from math import ceil
    return sorted(vals)[ceil(.95*len(vals))-1]


def render(data):
    result = ["# Paper 3 / Experiment E","",
        "Upstream: "+data["upstream_model"]+". One shared prefix (8,176 exact Qwen tokens).",
        "",
        "Times and sample integrals are per task unless noted. TTFT is client request to first visible text; "
        "ITL is the gap between visible SSE chunks (a proxy if a chunk contains multiple tokens). "
        "Upstream GPU·s is observed request-window occupancy, including request transfer, queue, and TTFT, "
        "not CUDA kernel time. Overlap is counted once per device and divided among active requests. "
        "Memory and energy include background/resident usage. Local energy is unavailable without readable "
        "package-power samples; missing combined energy is not estimated. Costs are API-rate equivalents, not charges.",
        "",
        "Each group admits up to c tasks and pins each remote worker to one pre-warmed slot where supported. "
        "Local generation is serialized; task throughput includes verifier and batch time. "
        "The c=4 table reuses the measured c=1 small-only reference. Warm raw replay reuses the exact C draft and normalized log bytes; all E arms use one upstream Qwen framing.",
        ""]
    def avg(rows,k):
        values = [r.get(k) for r in rows]
        return mean(values) if values and all(v is not None for v in values) else None
    def fmt(x):
        return "n/a" if x is None else f"{x:.3f}"
    for c in data["concurrency"]:
        grouped = {arm:[r for r in data["rows"] if r["arm"]==arm and
                   r["c"]==(1 if arm=="small_only" else c)] for arm in ARMS}
        b = grouped["large_only"]
        result.extend([f"## Concurrency {c}","",
          "| Arm | Solves | Tests | Escalations | Cached input % | Mean wall s | P95 TTFT ms | P95 ITL ms | Tasks/min | Peak upstream in flight |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for arm,rs in grouped.items():
            if not rs: continue
            us = [r["upstream"] for r in rs if r["upstream"]]
            uv = [u["usage"]["cached_tokens"] for u in us]
            pct = 100*sum(uv)/sum(u["usage"]["prompt_tokens"] for u in us) if us and None not in uv else None
            elapsed = sum({r["batch_id"]:r["batch_s"] for r in rs}.values())
            result.append(f"| {arm} | {sum(r['verdict']['passed'] for r in rs)}/{len(rs)} | "
                          f"{sum(r['verdict']['detail']['passed'] for r in rs)}/{6*len(rs)} | "
                          f"{sum(r['escalated'] for r in rs)}/{len(rs)} | "+
                          " | ".join(map(fmt,[pct,avg(rs,"wall_s"),
                          p95([u["ttft_ms"] for u in us if u["ttft_ms"] is not None]),
                          p95([x for u in us for x in u["chunk_gap_ms"]]),
                          60*len(rs)/elapsed]))+f" | {max(r.get('batch_peak_upstream_inflight',0) for r in rs)} |")
        result.extend(["","| Arm | Local s | Upstream GPU·s | Local GB·s | Upstream GB·s | Total GB·s | Local J | Upstream J | Total J | $ / 1k | $ saved % | Upstream GPU·s / GB·s / J saved % |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        def saved(rs,key):
            x,y = avg(rs,key),avg(b,key)
            return 100*(1-x/y) if x is not None and y else None
        for arm,rs in grouped.items():
            if not rs: continue
            keys = ("local_s","upstream_gpu_s","local_gbs","upstream_gbs","total_gbs",
                    "local_j","upstream_j","total_j")
            usd = avg(rs,"estimated_usd")
            vals = [fmt(avg(rs,k)) for k in keys]+[fmt(None if usd is None else 1000*usd),
                    fmt(saved(rs,"estimated_usd"))," / ".join(fmt(saved(rs,k)) for k in
                    ("upstream_gpu_s","upstream_gbs","upstream_j"))]
            result.append(f"| {arm} | "+" | ".join(vals)+" |")
        result.append("")
    return "\n".join(result)+"\n"


async def run(args):
    cp, sp = ROOT/"exp_c_closed_loop_mlx.json", ROOT/"small-warm.safetensors"
    assert sha(cp)==C_SHA and sha(sp)==SMALL_SHA
    cdata = json.loads(cp.read_text())
    assert cdata["fixtures"]=={t.name:sha256((spec(t)+t.suite+t.reference).encode()).hexdigest() for t in TASKS}
    thresholds = frozen_thresholds(cdata)
    refs = {(r["task"],r["arm"]):r for r in cdata["rows"]}
    isolation_preflight()
    upstream = Upstream(args.upstream_url,args.upstream_model,os.getenv("UPSTREAM_API_KEY"),
                        tuple(args.rates),llama=args.llama)
    rt = LocalUpstreamRuntime(upstream,cache_path=sp)
    assert rt.metadata["prefix_sha256"]==cdata["prefix_sha256"]
    c_tok = load_tokenizer(snapshot_path())
    notes = rt.tok.decode(encode(rt.tok,repository_notes())[:8168])
    c_prefix,c_tail = frames(c_tok,notes)
    assert c_prefix==rt.prefix
    # Coder and non-thinking Qwen use different completion frames. Keep one frame across E arms,
    # and verify the common body separately against the frozen C full-prompt token hash.
    data_protocol = "E tokenizer frame shared by all arms; C replay bytes checked in the frozen C frame."
    tasks = [t for t in TASKS if not args.smoke_task or args.smoke_task==t.name]
    assert tasks, "Unknown smoke task"
    data = dict(protocol_version=3,source_c_sha256=C_SHA,small_cache_sha256=SMALL_SHA,
                fixture_sha256=cdata["fixtures"],prefix_sha256=cdata["prefix_sha256"],
                prefix_bytes_sha256=sha256(rt.prefix_text.encode()).hexdigest(),fold_thresholds=cdata["fold_thresholds"],
                upstream_url=args.upstream_url,upstream_model=args.upstream_model,upstream_build=args.upstream_build,
                upstream_telemetry_url=args.upstream_telemetry_url,concurrency=args.concurrency,
                rates=args.rates,tasks=[t.name for t in tasks],rows=[])
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        assert all(saved[k]==v for k,v in data.items() if k!="rows"), "Resume configuration drift"
        data = saved
    data["raw_replay_protocol"] = data_protocol
    rows = data["rows"]
    seen = {(r["task"],r["arm"],r["c"]) for r in rows}
    assert len(seen)==len(rows)
    probes = await asyncio.to_thread(preflight,rt,max(args.concurrency) if args.llama else 1,args.llama)
    data.setdefault("preflight_sessions",[]).append(probes)
    print("Verified cold → warm cache:",json.dumps(probes),flush=True)
    save(args.output,data)
    with MacPower() as power:
        async def trial(task,arm,c,slot):
            fold,tau = thresholds[task.name]
            prev = refs[task.name,"naive_escalation"]
            historic = refs[task.name,"small_only"]["attempts"][0]
            hv = historic["verdict"]
            frozen_log = clean_output(hv["output"] or f"Verifier status: {hv['status']}") if arm=="warm_naive" else None
            r = await rt.run(task_prompt(task),verifier_fn=grader(task),arm=arm,tau=tau,
                             slot=slot if args.llama else None,raw_replay_log=frozen_log)
            if r["local"]:
                small = r["local"]
                if small["abort_token_pos"] is None:
                    assert small["ids_sha256"]==historic["ids_sha256"]
                    assert small["verdict"]["detail"]["passed"]==hv["passed"]
                if arm=="hybrid_escalate":
                    assert small["abort_token_pos"]==refs[task.name,"c2_early_abort_promote"]["abort_token_pos"]
            if arm=="warm_naive" and r["upstream"]:
                local = r["local"]
                assert local["text"]==prev["attempts"][0]["output"]
                assert local["verdict"]["detail"]["status"]==hv["status"]
                assert {k:v["status"] for k,v in local["verdict"]["detail"]["tests"].items()} == {
                    k:v["status"] for k,v in hv["tests"].items()}
                payload = local["text"]+"\n\n$ pytest -q --tb=short test_solution.py\n"+frozen_log
                suffix = "\nPrevious 4B attempt and raw pytest output:\n"+payload+"\nCorrect the implementation.\n"
                prompt = rt.prompt(task_prompt(task),suffix)
                assert sha256(prompt.encode()).hexdigest()==r["upstream"]["prompt_sha256"]
                c_hash = id_hash(c_prefix+encode(c_tok,task_prompt(task))+encode(c_tok,suffix)+c_tail)
                assert c_hash==prev["large_prompt_sha256"], f"Frozen raw replay parity failed on {task.name}"
                if args.llama:
                    expected = id_hash(rt.prefix+encode(rt.tok,task_prompt(task))+encode(rt.tok,suffix)+rt.tail)
                    assert r["upstream"]["prompt_ids_sha256"]==expected
                r["canonical_transcript_matches_c"] = True
                r["c_reconstructed_prompt_sha256"] = c_hash
                r["fresh_normalized_log_matches_c"] = frozen_log == local["verdict"]["raw_log"]
            return dict(r,task=task.name,arm=arm,c=c,fold=fold,tau=tau)

        order = [(1,"small_only")]+[(k,a) for k in args.concurrency for a in ARMS[1:]]
        for c,arm in order:
            remaining = [t for t in tasks if (t.name,arm,c) not in seen]
            if remaining and arm!="small_only" and args.llama:
                # Reset residual task-specific context between arms, not the already-warm static prefix.
                for slot in range(c):
                    await asyncio.to_thread(upstream.generate,rt.prefix,1,slot)
            for i in range(0,len(remaining),c):
                batch = remaining[i:i+c]
                read_local = lambda: dict(gb=rt.mx.get_active_memory()/1e9,watts=power.read())
                with Sampler(read_local) as loc, Sampler(gpu_reader(args.upstream_telemetry_url)) as up:
                    before = None
                    if arm!="small_only" and not args.llama:
                        try:
                            before = await asyncio.to_thread(upstream.metrics)
                        except OSError:
                            pass
                    start = monotonic()
                    new = await asyncio.gather(*(trial(task,arm,c,j) for j,task in enumerate(batch)))
                    elapsed = monotonic()-start
                    await asyncio.sleep(.105)
                measure(new,loc.samples,up.samples)
                remote_rows = [r for r in new if r["upstream"]]
                unknown = [r for r in remote_rows if r["upstream"]["usage"]["cached_tokens"] is None]
                if unknown and before:
                    after = await asyncio.to_thread(upstream.metrics)
                    if after and after[1]-before[1]==sum(r["upstream"]["usage"]["prompt_tokens"] for r in remote_rows):
                        known = sum(r["upstream"]["usage"]["cached_tokens"] or 0 for r in remote_rows)
                        if len(unknown)==1:
                            u = unknown[0]["upstream"]["usage"]
                            u.update(cached_tokens=after[0]-before[0]-known,cache_source="vllm_quiet_metrics_delta")
                            unknown[0]["estimated_usd"]=estimated_cost(u,upstream.rates)
                for r in remote_rows:
                    u = r["upstream"]["usage"]
                    cached = u["cached_tokens"]
                    if cached is None or cached <= .95*8176:
                        raise RuntimeError(f"Unproven warm cache for {r['task']}/{arm}: {u}. "
                                           "Aggregate counters cannot be split among concurrent requests.")

                if any(r["local"] and r["local_j"] is None for r in new):
                    warnings.warn("No sufficiently sampled passwordless powermetrics package power; local energy is null.")
                intervals = [tuple(r["upstream"]["window"]) for r in remote_rows]
                peak = max((sum(a<=point<b for a,b in intervals) for point,_ in intervals),default=0)
                for r in new:
                    r.update(batch_peak_upstream_inflight=peak,batch_s=elapsed,batch_id=f"{c}/{arm}/{batch[0].name}")
                    print(len(rows)+1,c,arm,r["task"],r["verdict"]["detail"]["passed"],flush=True)
                    rows.append(r)
                save(args.output,data)
    assert len(rows)==len(tasks)*(1+3*len(args.concurrency))
    assert sha(cp)==C_SHA and sha(sp)==SMALL_SHA
    digest = sha(args.output)
    report = render(data)+f"JSON SHA-256: `{digest}`\n"
    atomic_text(args.output.with_suffix(".md"),report)
    print(report,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-url",required=True)
    p.add_argument("--upstream-model",required=True)
    p.add_argument("--upstream-build",default="unspecified")
    p.add_argument("--upstream-telemetry-url",required=True)
    p.add_argument("--concurrency",default="1,4")
    p.add_argument("--smoke-task")
    p.add_argument("--output",type=type(REPORT),default=REPORT)
    p.add_argument("--llama",action="store_true",help="Exact tokenizer parity, per-slot warmup and reset; dedicated llama-server only.")
    p.add_argument("--rates",nargs=3,type=float,default=[1.,.1,3.],metavar=("UNCACHED","CACHED","OUTPUT"))
    args = p.parse_args()
    args.concurrency = [int(n) for n in args.concurrency.split(",")]
    if len(set(args.concurrency))!=len(args.concurrency) or min(args.concurrency)<1:
        p.error("Concurrency must be unique positive integers")
    if args.smoke_task and args.output==REPORT:
        p.error("Use a separate --output for smoke tests")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.with_suffix(".lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(run(args))


if __name__=="__main__":
    main()
