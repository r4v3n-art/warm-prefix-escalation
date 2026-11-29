"""Four sequential failed branches, with identical exploration budgets per arm."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, median

import mlx.core as mx
from mlx_lm import load
import numpy as np

from benchmarks.constraint_fixtures import segments
from benchmarks.mlx_scale_pilot import MODEL, REVISION, distribution_metrics, id_hash, milliseconds, now, score, snapshot_path
from kv_reanchor.mlx_backend import MLXVerifierKVState

MODES = ("Oracle", "A", "C2")
PROBE_TOKENS = 32
GIB = 1024**3


def fixture(tok, task, branches, branch_tokens):
    d = segments(tok, task, branches*branch_tokens+512)
    dead = d["dead"][:branches*branch_tokens]
    assert len(dead)==branches*branch_tokens
    chunks = [dead[b*branch_tokens:(b+1)*branch_tokens] for b in range(branches)]
    stubs = [tok.encode(f"\n[VERIFIED DEAD-END {b+1}]: Task {task+1}'s temporary rewrite failed public branch checks; reject its stale overrides.\n",
                        add_special_tokens=False) for b in range(branches)]
    return d, chunks, stubs


def run_mode(model,tok,d,chunks,stubs,mode,ref):
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    origin=now()
    s=MLXVerifierKVState(model,chunk_tokens=512)
    s.prefill_span("pinned",d["pinned"],"spec",pinned=True)
    branch_rows=[]
    stub_hashes=[]
    expected_prompt=list(d["pinned"])
    for i,(dead,stub) in enumerate(zip(chunks,stubs),start=1):
        ckpt=s.checkpoint()
        if mode=="Oracle":
            s.prefill_span(f"stub-{i}",stub,"stub",pinned=True)
            expected_prompt.extend(stub)
            stub_hashes.append(id_hash(s.ids))
            continue
        start=now()
        s.prefill_span(f"dead-{i}",dead)
        after_prefill=now()
        # Suppress early stopping during synthetic probes so both arms perform
        # precisely 32 cached model decode steps; final output uses true EOS.
        probe,_=s.generate(PROBE_TOKENS,())
        assert len(probe)==PROBE_TOKENS
        after_probe=now()
        before_cut=s.checkpoint()
        assert before_cut==ckpt+len(dead)+PROBE_TOKENS
        cut_ms=stub_ms=None
        post_cut=None
        if mode=="C2":
            s.rollback_to(ckpt)
            after_cut=now()
            post_cut=s.checkpoint()
            assert post_cut==ckpt and s.ids==expected_prompt
            cut_ms=milliseconds(after_probe,after_cut)
            s.prefill_span(f"stub-{i}",stub,"stub",pinned=True)
            stub_ms=milliseconds(after_cut,now())
            expected_prompt.extend(stub)
            stub_hashes.append(id_hash(s.ids))
        else:
            expected_prompt.extend(dead)
            expected_prompt.extend(probe)
        branch_rows.append(dict(branch=i,start_tokens=ckpt,pre_cut_tokens=before_cut,
            post_cut_tokens=post_cut,post_branch_tokens=s.checkpoint(),probe_tokens=len(probe),
            probe_ids=probe,branch_prefill_ms=milliseconds(start,after_prefill),
            probe_decode_ms=milliseconds(after_prefill,after_probe),
            prefill_probe_ms=milliseconds(start,after_probe),rollback_ms=cut_ms,stub_ms=stub_ms))
    s.prefill_span("valid",d["valid"])
    s.prefill_span("query",d["query"])
    expected_prompt+=d["valid"]+d["query"]
    assert s.ids==expected_prompt and s.checkpoint()==len(expected_prompt)
    ready=now()
    final_logits=s.logits
    generated,stop=s.generate(28,tok.eos_token_ids)
    finished=now()
    logits=np.array(final_logits,dtype=np.float32)
    assert np.isfinite(logits).all()
    output=tok.decode(generated,skip_special_tokens=True)
    prompt_hash=id_hash(expected_prompt)
    if ref is None:
        assert mode=="Oracle"
        ref=dict(logits=logits,generated=generated,stop=stop,prompt_sha=prompt_hash,stub_hashes=stub_hashes)
    kl,diff,equal=distribution_metrics(ref["logits"],logits)
    if mode=="C2":
        assert ref["stub_hashes"]==stub_hashes and prompt_hash==ref["prompt_sha"]
    row=dict(mode=mode,expected=d["answer"],output=output,generated=generated,stop_token=stop,
        **score(output,d["answer"]),prompt_tokens=len(expected_prompt),
        prompt_sha256=prompt_hash,oracle_sha_match=prompt_hash==ref["prompt_sha"],stub_hashes=stub_hashes,
        output_match=(generated,stop)==(ref["generated"],ref["stop"]),bit_identical_logits=equal,
        kl=kl,max_abs_logit_diff=diff,branches=branch_rows,
        total_rollback_ms=sum(x["rollback_ms"] or 0 for x in branch_rows) if mode=="C2" else None,
        e2e_ms=milliseconds(origin,finished),ready_ms=milliseconds(origin,ready),
        final_decode_ms=milliseconds(ready,finished),final_decode_tokens=len(generated),
        peak_mlx_gib=mx.get_peak_memory()/GIB,
        kv_dtype=str(s.cache[0].keys.dtype),kv_allocated_gib=sum(c.nbytes for c in s.cache)/GIB)
    del s.cache,s
    mx.clear_cache()
    return row,ref


def summary(rows, branches):
    data={}
    for mode in MODES:
        group=[r for r in rows if r["mode"]==mode]
        kls=[r["kl"] for r in group]
        data[mode]=dict(n=len(group),
            **{k:sum(r[k] for r in group) for k in ("all_constraints","exact_fields","correct_candidate",
                "joint_success","output_match","bit_identical_logits","oracle_sha_match")},
            kl_mean=mean(kls),kl_median=median(kls),kl_max=max(kls),max_diff=max(r["max_abs_logit_diff"] for r in group),
            e2e_ms_p50=median(r["e2e_ms"] for r in group),e2e_ms_total=sum(r["e2e_ms"] for r in group),
            final_decode_ms_p50=median(r["final_decode_ms"] for r in group),
            branch_ms_p50=[median(r["branches"][i]["prefill_probe_ms"] for r in group) for i in range(branches)] if mode!="Oracle" else [],
            branch_end_tokens_p50=[median(r["branches"][i]["post_branch_tokens"] for r in group) for i in range(branches)] if mode!="Oracle" else [],
            branch_prefill_ms_p50=[median(r["branches"][i]["branch_prefill_ms"] for r in group) for i in range(branches)] if mode!="Oracle" else [],
            branch_probe_ms_p50=[median(r["branches"][i]["probe_decode_ms"] for r in group) for i in range(branches)] if mode!="Oracle" else [],
            rollback_ms_p50=median(r["total_rollback_ms"] for r in group) if mode=="C2" else None,
            peak_mlx_gib=max(r["peak_mlx_gib"] for r in group))
    rates={}
    for t in sorted({r["task"] for r in rows}):
        per={r["mode"]:r for r in rows if r["task"]==t}
        rates[t]=per["A"]["e2e_ms"]/per["C2"]["e2e_ms"]
    return data,dict(ratio_of_totals=data["A"]["e2e_ms_total"]/data["C2"]["e2e_ms_total"],
                     median_paired_speedup=median(rates.values()),task_speedup=rates)


def report(meta,rows,s,rates,sha):
    a=["# Step 3A: MLX multi-branch rollback","",
       f"{meta['branches']} sequential branches × {meta['branch_tokens']:,} tokens + 32 greedy probe tokens each. "
       "Both arms decode a fixed 32 tokens per rejected branch, without early stopping. Final answers stop at normal EOS. "
       "Model and weights are the pinned Step 2 Qwen3-Coder 4-bit snapshot; inference is local on Apple M4 Max.","",
       "| Mode | Constraints | Fields | Candidate | Joint | Output match | Bit-identical logits | KL mean / median / max | Max logit Δ | Peak MLX GiB |",
       "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for m,x in s.items():
        n=x["n"]
        a.append(f"| {m} | {x['all_constraints']}/{n} | {x['exact_fields']}/{4*n} | {x['correct_candidate']}/{n} | "
                 f"{x['joint_success']}/{n} | {x['output_match']}/{n} | {x['bit_identical_logits']}/{n} | "
                 f"{x['kl_mean']:.6g} / {x['kl_median']:.6g} / {x['kl_max']:.6g} | {x['max_diff']:.6g} | {x['peak_mlx_gib']:.3f} |")
    a += ["","**Median timing per task (ms)**","",
          "| Mode | Prefill + probe by branch | Rollback total | Final decode | End-to-end |",
          "|---|---|---:|---:|---:|"]
    for m,x in s.items():
        vals=" / ".join(f"{v:.1f}" for v in x["branch_ms_p50"]) or "n/a"
        roll=f"{x['rollback_ms_p50']:.3f}" if x["rollback_ms_p50"] is not None else "n/a"
        a.append(f"| {m} | {vals} | {roll} | {x['final_decode_ms_p50']:.1f} | {x['e2e_ms_p50']:.1f} |")
    a += ["",f"**A / C2 end-to-end: {rates['ratio_of_totals']:.3f}×** across summed task times "
          f"({rates['median_paired_speedup']:.3f}× median paired ratio). Includes all four prefills and probes, trims and stubs where "
          "applicable, and the final greedy response; excludes model loading, scoring and cache cleanup. "
          "MLX trim bounds the logical attention length; it does not deallocate the backing buffer.",
          "", "Post-branch logical lengths (median across tasks):"]
    for m in ("A","C2"):
        a.append(f"- {m}: "+", ".join(f"{int(v):,}" for v in s[m]["branch_end_tokens_p50"])+" tokens.")
    a += ["",f"Oracle/C2 final token SHA match: {s['C2']['oracle_sha_match']}/{s['C2']['n']}; checked at each stub boundary as well.",
          "", "| Task | Oracle fields / candidate | A fields / candidate / KL | C2 fields / candidate / KL | A / C2 |",
          "|---|---|---|---|---:|"]
    for t,v in rates["task_speedup"].items():
        ms={r["mode"]:r for r in rows if r["task"]==t}
        cells=[]
        for m in MODES:
            r=ms[m]
            cells.append(f"{r['exact_fields']}/4 / {'yes' if r['correct_candidate'] else 'no'}"+(f" / {r['kl']:.5g}" if m!="Oracle" else ""))
        a.append(f"| {ms['Oracle']['expected'][0]} | "+" | ".join(cells)+f" | {v:.3f}× |")
    a += ["",f"JSON SHA-256: `{sha}`",""]
    return "\n".join(a)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--branches",type=int,default=4,choices=range(1,5))
    p.add_argument("--branch-tokens",type=int,default=4096,choices=(4096,8192))
    p.add_argument("--tasks",type=int,default=10,choices=range(1,11))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    mx.set_default_device(mx.gpu)
    mx.random.seed(18125)
    model,tok=load(snapshot_path(),lazy=False)
    model.eval()
    mx.eval(model.parameters())
    probe=MLXVerifierKVState(model)
    layers=len(probe.cache)
    del probe
    meta=dict(model=MODEL,revision=REVISION,device=mx.device_info(),mlx=version("mlx"),
        mlx_lm=version("mlx-lm"),cache_layers=layers,chunk_tokens=512,branches=a.branches,
        branch_tokens=a.branch_tokens,probe_tokens=PROBE_TOKENS,seed=18125)
    rows=[]
    for t in range(1,a.tasks+1):
        d,chunks,stubs=fixture(tok,t-1,a.branches,a.branch_tokens)
        ref=None
        for m in ("Oracle","A","C2") if t%2 else ("Oracle","C2","A"):
            row,ref=run_mode(model,tok,d,chunks,stubs,m,ref)
            row["task"]=t
            rows.append(row)
            with (a.out/"trials.jsonl").open("a") as f:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            print(f"{t:02} {m} e2e_ms={row['e2e_ms']:.1f} KL={row['kl']:.6g} "
                  f"bit_exact={row['bit_identical_logits']} peak={row['peak_mlx_gib']:.3f} GiB",flush=True)
    s,rates=summary(rows,a.branches)
    artifact=dict(metadata=meta,rows=rows,summary=s,speedup=rates)
    target=a.out/"results.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(artifact,indent=2,allow_nan=False)+"\n")
    tmp.replace(target)
    md=report(meta,rows,s,rates,hashlib.sha256(target.read_bytes()).hexdigest())
    (a.out/"RESULTS_MULTIBRANCH.md").write_text(md)
    print(md,flush=True)


if __name__=="__main__":
    main()
