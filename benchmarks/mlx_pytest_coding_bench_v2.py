"""Step 3B-v2: strict wrong-approach fixtures and configurable final decode budget."""
import argparse
from dataclasses import asdict
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
from statistics import mean, median

import mlx.core as mx
from mlx_lm import load
import numpy as np

from benchmarks.coding_tasks import spec
from benchmarks.coding_tasks_v2 import TASKS
from benchmarks.coding_verifier import extract, verify, failure_stub, isolation_preflight
from benchmarks.mlx_scale_pilot import MODEL, REVISION, distribution_metrics, id_hash, milliseconds, now, snapshot_path
from kv_reanchor.mlx_backend import MLXVerifierKVState

MODES = "Oracle", "A", "B", "C2"
PROBE = 32
DEFAULT_MAX_CODE = 1024
GIB = 1024**3
END = "\nUse the original requested API. Provide the complete solution now, not an explanation.\n"


def fixture(tok,t,n,depth,pre):
    def enc(s): return list(tok.encode(s,add_special_tokens=False))
    def frame(request):
        return list(tok.apply_chat_template(
            [{"role":"system","content":"You are implementing a Python function for a local coding benchmark."},
             {"role":"user","content":request}],add_generation_prompt=True,tokenize=True))
    # The pinned span starts the user turn, leaving it open until final_instruction.
    framed = frame(spec(t))
    ending = enc("<|im_end|>\n<|im_start|>assistant\n")
    if framed[-len(ending):] != ending:
        raise ValueError("unexpected Qwen chat envelope")
    d = dict(pinned=framed[:-len(ending)], tail=enc(END)+ending,
             lossy=frame(spec(t,lossy=True)+f"\nA previous draft failed public tests on {n} attempts. Replace it.\n"+END),
             branches=[], stubs=[])
    for i in range(n):
        source,target,_=t.draft(i)
        outcome=pre[t.name]["branches"][i]
        assert target==outcome["target"]
        full_log=outcome["verdict"]["output"]
        full_log=re.sub(r"/tmp/[^/\s]+/pytest\.xml", "/tmp/isolated/pytest.xml", full_log)
        full_log=re.sub(r" in [0-9.]+s", " in [elapsed]", full_log)
        full_log=re.sub(r"0x[0-9a-fA-F]+", "0xADDR", full_log)
        header=(f"\n[Development transcript {i+1}: {t.name}]\n"
                "Working draft in solution.py, not a verified solution:\n"
                +chr(96)*3+"python\n"+source+chr(96)*3+"\n"
                "$ pytest -q --tb=short test_solution.py\n"+full_log+"\n"
                "Legacy module inspection and diagnostic runner (simulated log excerpts):\n")
        toks=enc(header)
        if len(toks)>=depth: raise ValueError("branch depth is too small for draft and traceback")
        rng=random.Random(f"18125/{t.name}/{i}")
        label=["test collect","legacy adapter","workspace scan","replay fixture","fixture setup","draft audit"]
        mods=["compat","cli_fixtures","reporting","registry","historical_inputs","field_aliases"]
        rows=[]
        for j in range(depth//12):
            a,b,c=rng.sample(range(1000,9999),3)
            rows.append(f"\nCI trace {j:04d} {rng.choice(label)}: legacy/{rng.choice(mods)}.py:{a%200+1} "
                        f"run_id={a} fixture={t.name}/{b} count={c%29} "
                        f"state={rng.choice(['collecting','cached','ignored','retrying'])} "
                        "Diagnostic: old compatibility path is not authoritative for the current specification.")
        payload=enc("".join(rows))
        if len(payload)<depth-len(toks): raise ValueError("insufficient decoy payload")
        d["branches"].append(toks+payload[:depth-len(toks)])
        d["stubs"].append(enc(outcome["stub"]))
    return d,enc


def run_mode(model,tok,t,d,enc,mode,ref,max_code_tokens):
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    origin=now()
    s=MLXVerifierKVState(model,chunk_tokens=512)
    s.prefill_span("spec",d["lossy"] if mode=="B" else d["pinned"],"spec",pinned=True)
    expected=list(s.ids)
    branches=[]
    verify_time_in_e2e=0.0
    for i,(dead,stub) in enumerate(zip(d["branches"],d["stubs"])):
        if mode=="B":
            break
        if mode=="Oracle":
            s.prefill_span(f"stub-{i}",stub,"stub",pinned=True)
            expected.extend(stub)
            continue
        saved=s.checkpoint()
        begin=now()
        s.prefill_span(f"dead-{i}",dead)
        codes,_=s.generate(PROBE,())
        after_probe=now()
        assert len(codes)==PROBE and s.checkpoint()==saved+len(dead)+PROBE
        # Both live exploration arms run the same verifier. The probe is fixed work;
        # the controlled draft, not the probe output, is the patch actually checked.
        start_ver=now()
        result=verify(t,t.draft(i)[0])
        assert result.total==6 and result.passed<=2 and len(result.tests)==6
        observed=failure_stub(t,i,result)
        typed=enc(observed)
        end_ver=now()
        verify_time_in_e2e+=milliseconds(start_ver,end_ver)
        assert typed==stub, "runtime pytest failure no longer matches the frozen fixture"
        cut=stub_ms=None
        if mode=="C2":
            s.rollback_to(saved)
            done_cut=now()
            assert s.checkpoint()==saved and s.ids==expected
            s.prefill_span(f"stub-{i}",typed,"stub",pinned=True)
            done_stub=now()
            cut=milliseconds(end_ver,done_cut)
            stub_ms=milliseconds(done_cut,done_stub)
            expected.extend(typed)
        else:
            expected+=dead+codes
        branches.append(dict(branch=i+1,probe_count=len(codes),
            prefill_probe_ms=milliseconds(begin,after_probe),pytest_ms=result.millis,
            stub_ms=stub_ms,rollback_ms=cut,stub_text=observed,verdict=asdict(result),
            tokens_after=s.checkpoint()))
    if mode!="B":
        s.prefill_span("final",d["tail"])
        expected+=d["tail"]
    assert s.ids==expected
    ready=now()
    final_logits=s.logits
    generated,stop=s.generate(max_code_tokens,tok.eos_token_ids)
    finished=now()
    raw_ms=milliseconds(origin,finished)
    peak=mx.get_peak_memory()/GIB
    kv_gib=sum(c.nbytes for c in s.cache)/GIB
    logits=np.array(final_logits,dtype=np.float32)
    assert np.isfinite(logits).all()
    del final_logits,s
    mx.clear_cache()
    prompt_hash=id_hash(expected)
    if ref is None:
        assert mode=="Oracle"
        ref=(logits,generated,stop,prompt_hash)
    kl,diff,equal=distribution_metrics(ref[0],logits)
    if mode=="C2":
        assert prompt_hash==ref[3]
    output=tok.decode(generated,skip_special_tokens=True)
    src=extract(output)
    score_begin=now()
    score=verify(t,src)
    score_wall=milliseconds(score_begin,now())
    return dict(task=t.name,mode=mode,passed=score.passed,total=score.total,full_pass=score.full_pass,
        syntax_valid=src is not None,verdict=asdict(score),raw_output=output,output_token_ids=generated,
        output_tokens=len(generated),stop_token=stop,hit_code_cap=len(generated)==max_code_tokens,prompt_tokens=len(expected),
        prompt_sha256=prompt_hash,oracle_sha_match=prompt_hash==ref[3],bit_identical_logits=equal,
        output_match=(generated,stop)==(ref[1],ref[2]),kl=kl,max_abs_logit_diff=diff,
        branches=branches,e2e_ms_excluding_pytest=raw_ms-verify_time_in_e2e,
        e2e_ms_including_pytest=raw_ms+score_wall,
        verifier_wall_ms=verify_time_in_e2e+score_wall,
        branch_verifier_overhead_ms=verify_time_in_e2e,
        final_decode_ms=milliseconds(ready,finished),
        rollback_ms=sum(x["rollback_ms"] or 0 for x in branches) if mode=="C2" else None,
        total_pytest_ms=score.millis+sum(x["pytest_ms"] for x in branches),
        peak_mlx_gib=peak,kv_allocated_gib=kv_gib),ref


def summarize(rows):
    groups={m:[r for r in rows if r["mode"]==m] for m in MODES}
    out={}
    for m,g in groups.items():
        kl=[r["kl"] for r in g]
        d={k:sum(r[k] for r in g) for k in ("passed","total","full_pass","syntax_valid",
             "output_match","bit_identical_logits","oracle_sha_match","hit_code_cap")}
        d.update(n=len(g),kl_mean=mean(kl),kl_median=median(kl),kl_max=max(kl),
                 max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in g))
        for k in ("final_decode_ms","e2e_ms_excluding_pytest","e2e_ms_including_pytest","total_pytest_ms"):
            d[k+"_p50"]=median(r[k] for r in g)
            d[k+"_sum"]=sum(r[k] for r in g)
        d["rollback_ms_p50"]=median(r["rollback_ms"] for r in g) if m=="C2" else None
        d["branch_ms_p50"]=[median(r["branches"][i]["prefill_probe_ms"] for r in g)
                             for i in range(len(g[0]["branches"]))]
        for k in ("peak_mlx_gib","kv_allocated_gib"):
            d[k]=max(r[k] for r in g)
        out[m]=d
    return out


def report(meta,rows,s,sha):
    n=s["Oracle"]["n"]
    speed=s["A"]["e2e_ms_excluding_pytest_sum"]/s["C2"]["e2e_ms_excluding_pytest_sum"]
    with_ver=s["A"]["e2e_ms_including_pytest_sum"]/s["C2"]["e2e_ms_including_pytest_sum"]
    lines=["# Step 3B-v2: True dead-end pytest benchmark","",
        f"{meta['branches']} failed exploration branches × {meta['branch_tokens']:,} tokens, with {PROBE} greedy probe tokens per branch. "
        f"Final decode cap: {meta['max_code_tokens']:,} tokens. Qwen3-Coder-30B-A3B 4-bit, pinned revision `{meta['revision']}`. "
        "All 10 unchanged references passed 6/6. Each of the 30 independently authored wrong-approach drafts passed at most 2/6 and reproduced its targeted failure in a fresh pytest process.","",
        "| Mode | Full pass | Unit tests | Syntax valid | Hit code cap | Exact output | Equal logits | KL mean / med / max | Peak MLX GiB | KV GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for m,v in s.items():
        lines.append(f"| {m} | {v['full_pass']}/{n} | {v['passed']}/{v['total']} | {v['syntax_valid']}/{n} | "
          f"{v['hit_code_cap']}/{n} | {v['output_match']}/{n} | {v['bit_identical_logits']}/{n} | "
          f"{v['kl_mean']:.6g} / {v['kl_median']:.6g} / {v['kl_max']:.6g} | {v['peak_mlx_gib']:.3f} | {v['kv_allocated_gib']:.3f} |")
    lines+=["","| Mode | Branch prefill + probe (ms) | Total rollback (ms) | Final decode (ms) | End-to-end excl. pytest (ms) | Pytest (ms) | End-to-end incl. pytest (ms) |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for m,v in s.items():
        branch=" / ".join(f"{q:.1f}" for q in v["branch_ms_p50"]) or "n/a"
        cut=f"{v['rollback_ms_p50']:.3f}" if m=="C2" else "n/a"
        lines.append(f"| {m} | {branch} | {cut} | {v['final_decode_ms_p50']:.1f} | "
            f"{v['e2e_ms_excluding_pytest_p50']:.1f} | {v['total_pytest_ms_p50']:.1f} | {v['e2e_ms_including_pytest_p50']:.1f} |")
    lines+=["",f"Timings are medians per task. **A / C2: {speed:.3f}× excluding pytest; {with_ver:.3f}× including pytest**, "
        "using the ratio of summed times. Model load and fixture preflight are excluded. Pytest column is subprocess time; the inclusive timing also captures Docker startup and teardown. "
        "Memory columns are maxima across tasks; KV is allocated backing storage after final decode.",
        "",f"C2 final-prompt SHA-256 matched Oracle on {s['C2']['oracle_sha_match']}/{n} tasks. "
        "Each A/C2 branch actually invokes pytest on a wrong-approach draft, not an edited reference solution. The 32-token probe simulates inference work "
        "but does not author the branch patch; this is not an autonomous debugging benchmark. Oracle reuses frozen verifier-derived stubs. "
        "B starts from lossy text omitting the last two invariants and retaining only a coarse failure summary. "
        "The branch padding represents simulated CI noise, not harvested production logs. "
        "Treat this as a paired microbenchmark, not a general coding success estimate.","",
        "| Task | Oracle | A | B | C2 |",
        "|---|---|---|---|---|"]
    for t in dict.fromkeys(r["task"] for r in rows):
        per={r["mode"]:r for r in rows if r["task"]==t}
        lines.append("| "+t+" | "+" | ".join(
             f"{per[m]['passed']}/{per[m]['total']} ({per[m]['verdict']['status']}{', cap' if per[m]['hit_code_cap'] else ''})" for m in MODES)+" |")
    lines+=["",f"JSON SHA-256: `{sha}`",""]
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--branches",type=int,default=3,choices=range(1,4))
    p.add_argument("--branch-tokens",type=int,default=4096)
    p.add_argument("--max-code-tokens",type=int,default=DEFAULT_MAX_CODE)
    p.add_argument("--tasks",type=int,default=10,choices=range(1,11))
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.max_code_tokens<=0:
        p.error("--max-code-tokens must be positive")
    pre=json.loads(a.preflight.read_text())
    assert set(pre)=={t.name for t in TASKS}
    for t in TASKS:
        frozen=pre[t.name]
        assert frozen["reference"]["passed"]==frozen["reference"]["total"]==6
        assert frozen["suite_sha256"]==hashlib.sha256(t.suite.encode()).hexdigest()
        assert len(frozen["branches"])==3
        for i,entry in enumerate(frozen["branches"]):
            source,target,_=t.draft(i)
            assert entry["draft_sha256"]==hashlib.sha256(source.encode()).hexdigest()
            verdict=entry["verdict"]
            assert verdict["total"]==6 and verdict["passed"]<=2 and verdict["status"]=="test_failed"
            assert len(verdict["tests"])==6 and verdict["tests"][target]["status"]=="failure"
    isolation_preflight()
    a.out.mkdir(parents=True,exist_ok=False)
    mx.set_default_device(mx.gpu)
    mx.random.seed(18125)
    model,tok=load(snapshot_path(),lazy=False)
    model.eval()
    mx.eval(model.parameters())
    meta=dict(model=MODEL,revision=REVISION,device=mx.device_info(),mlx=version("mlx"),
              mlx_lm=version("mlx-lm"),branches=a.branches,branch_tokens=a.branch_tokens,
              max_code_tokens=a.max_code_tokens,probe_tokens=PROBE,chunk_tokens=512,
              preflight_sha256=hashlib.sha256(a.preflight.read_bytes()).hexdigest())
    rows=[]
    with (a.out/"trials.jsonl").open("x") as journal:
        for task in TASKS[:a.tasks]:
            d,enc=fixture(tok,task,a.branches,a.branch_tokens,pre)
            ref=None
            for mode in MODES:
                row,ref=run_mode(model,tok,task,d,enc,mode,ref,a.max_code_tokens)
                rows.append(row)
                journal.write(json.dumps(row,allow_nan=False)+"\n")
                journal.flush()
                print(task.name,mode,f"{row['passed']}/{row['total']}",row["verdict"]["status"],
                      "KL",row["kl"],"prompt parity",row["oracle_sha_match"],flush=True)
    s=summarize(rows)
    f=a.out/"results.json"
    f.write_text(json.dumps(dict(meta=meta,summary=s,rows=rows),indent=2,allow_nan=False)+"\n")
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    (a.out/"RESULTS_PYTEST_V2.md").write_text(report(meta,rows,s,sha))
    print(report(meta,rows,s,sha),flush=True)


if __name__=="__main__":
    main()
