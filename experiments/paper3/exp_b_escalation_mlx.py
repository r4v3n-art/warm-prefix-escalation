"""Paper 3 B: compare transcript replay against model-specific warm-prefix reuse."""
import argparse
from dataclasses import asdict
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from statistics import mean
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import load_prompt_cache, save_prompt_cache
import numpy as np

from benchmarks.coding_tasks import spec
from benchmarks.coding_tasks_v2 import TASKS
from benchmarks.coding_verifier import extract, verify, isolation_preflight
from benchmarks.mlx_scale_pilot import MODEL, REVISION, id_hash, now, milliseconds, snapshot_path
from kv_reanchor.mlx_backend import MLXVerifierKVState
from kv_reanchor.spans import Span

SMALL = "mlx-community/Qwen3-4B-4bit"
ARMS = ("small_only", "large_only", "naive_escalation", "c2_escalation")
INSTRUCTION = "\nImplement the task above. Return exactly one fenced Python code block.\n"
SYSTEM = ("Implement the active Python task using only its specification. "
          "The following synthetic repository notes describe workflow and prior sessions, "
          "not requirements or solutions for the active task.\n\n")


def encode(tok, text):
    return list(tok.encode(text, add_special_tokens=False))


def repository_notes():
    sections = ["packaging", "formatting", "release", "test collection", "fixtures",
                "workspace", "CI output", "documentation"]
    return SYSTEM + "".join(
        f"Repository notebook {i:03d} ({sections[i % len(sections)]}). "
        f"CI checked revision workspace-{1100+i}; archival run ended cleanly. "
        "Package layout: solution.py is the public implementation and test_solution.py is read-only. "
        "Run the public unit suite in the isolated fixture directory. "
        "XUnit output reports one case per test. Do not treat archived run status as active evidence. "
        "Python standard library only. Keep changes local to the requested implementation.\n"
        for i in range(200))


def frames(tok, notes):
    marker = "PAPER3_ACTIVE_TASK_BOUNDARY_8891"
    framed = tok.apply_chat_template(
        [{"role":"system","content":notes},{"role":"user","content":marker}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False)
    head, tail = framed.split(marker)
    assert "<think>" not in head and tail.count("<think>") == tail.count("</think>")
    return encode(tok, head), encode(tok, tail)


def clean_output(log):
    return re.sub(r" in [0-9.]+s", " in [elapsed]", re.sub(
        r"0x[0-9a-fA-F]+", "0xADDR", re.sub(
            r"/tmp/[^/\s]+/pytest\.xml", "/tmp/isolated/pytest.xml", log)))


def failure_stub(tok, result):
    failed = [(n, x) for n, x in sorted(result.tests.items()) if x["status"] != "passed"]
    names = ", ".join(n for n, _ in failed)
    detail = " ".join(clean_output(failed[0][1].get("message","")).split()) if failed else ""
    if not detail:
        detail = " ".join(clean_output(result.output).split())[:180]
    text = (f"\n[VERIFIED PYTEST FAILURE] {result.passed}/{result.total} passed; "
            f"{result.status}. {names}. {detail}")
    directive = "\nUse this verified feedback to correct the implementation while preserving the original API and all task constraints.\n"
    content_ids = encode(tok,text)
    while len(encode(tok,text+directive))>80 and content_ids:
        content_ids.pop()
        text = tok.decode(content_ids).rstrip("\ufffd")
    return text+directive


def state_for(model, prefix, warm=None, metadata=None):
    s = MLXVerifierKVState(model, chunk_tokens=512)
    start = now()
    if warm is None:
        s.prefill_span("repo", prefix, "system", pinned=True)
    else:
        caches, found = load_prompt_cache(str(warm), return_metadata=True)
        if found != metadata or len(caches) != len(s.cache):
            raise RuntimeError("cache identity mismatch")
        if any(type(c) is not type(expected) for c, expected in zip(caches,s.cache)):
            raise RuntimeError("cache layer type mismatch")
        s.cache = caches
        s.ids = list(prefix)
        s.registry.add(Span("repo",0,len(prefix),"system",True))
        s.checkpoint()
        mx.eval([c.state for c in s.cache])
    return s, milliseconds(start,now())


def decode(s, tok, cap, entropy=False):
    generated, entropies = [], []
    for _ in range(cap):
        logits = s.logits
        pick = mx.argmax(logits)
        if entropy:
            logp = logits - mx.logsumexp(logits)
            ent = -mx.sum(mx.exp(logp) * logp)
            mx.eval(pick, ent)
            entropies.append(ent.item())
        token = pick.item()
        if token in tok.eos_token_ids:
            break
        generated.append(token)
        s._forward([token])
    return generated, entropies


def grade(task,tok,ids):
    raw=tok.decode(ids,skip_special_tokens=True)
    source=extract(raw)
    # Only the existing isolated, network-disabled pytest runner sees generated code.
    started=time.perf_counter()
    verdict=verify(task,source)
    return raw, verdict, milliseconds(started,time.perf_counter())


def run_trial(task,arm,models,tokens,prefix,ends,paths,metadata,cap):
    small,large=models
    st,lt=tokens
    mx.clear_cache()
    mx.reset_peak_memory()
    start=now()
    small_ms=large_prefill_ms=large_decode_ms=cache_load_ms=0.0
    rollback_ms=verify_wall_ms=0.0
    large_prefill_tokens=large_task_tokens=large_feedback_tokens=0
    escalated=False
    stub=None
    first=None
    attempts=[]
    if arm!="large_only":
        s,ms=state_for(small,prefix,paths[0],metadata[0])
        cache_load_ms+=ms
        sm=now()
        task_ids=encode(st,spec(task)+INSTRUCTION)
        s.prefill_span("task",task_ids,"spec",pinned=True)
        checkpoint=s.checkpoint()
        s.prefill_span("answer-1",ends[0])
        ids,ents=decode(s,st,cap,entropy=True)
        small_ms+=milliseconds(sm,now())
        raw,v,ver_ms=grade(task,st,ids)
        verify_wall_ms+=ver_ms
        first=dict(mean_token_entropy=mean(ents),max_token_entropy=max(ents),
                   entropy_positions=len(ents),tests_passed=v.passed,
                   ids_sha256=id_hash(ids))
        attempts.append(dict(model="small",verdict=asdict(v),output=raw,
                             output_tokens=len(ids),hit_code_cap=len(ids)==cap))
        if not v.full_pass and arm in ("small_only","c2_escalation"):
            t=now()
            s.rollback_to(checkpoint)
            assert s.ids==prefix+task_ids
            rollback_ms=milliseconds(t,now())
            stub=failure_stub(st if arm=="small_only" else lt,v)
        if not v.full_pass and arm=="small_only":
            sm=now()
            s.prefill_span("retry",encode(st,stub)+ends[0],"stub")
            ids,_=decode(s,st,cap)
            small_ms+=milliseconds(sm,now())
            raw,v,ver_ms=grade(task,st,ids)
            verify_wall_ms+=ver_ms
            attempts.append(dict(model="small",verdict=asdict(v),output=raw,
                                 output_tokens=len(ids),hit_code_cap=len(ids)==cap))
        del s
        gc.collect()
        mx.clear_cache()
        escalated=arm in ("naive_escalation","c2_escalation") and not v.full_pass
    if arm=="large_only" or escalated:
        cold=arm=="naive_escalation"
        s,ms=state_for(large,prefix,None if cold else paths[1],metadata[1])
        if not cold:
            cache_load_ms+=ms
        begin=now()
        task_ids=encode(lt,spec(task)+INSTRUCTION)
        s.prefill_span("task",task_ids,"spec",pinned=True)
        rest=[]
        if cold:
            log=v.output or f"Verifier status: {v.status}"
            raw_transcript=(raw+"\n\n$ pytest -q --tb=short test_solution.py\n"
                            +clean_output(log))
            rest=encode(lt,"\nPrevious 4B attempt and raw pytest output:\n"+raw_transcript+
                        "\nCorrect the implementation.\n")
        elif escalated:
            rest=encode(lt,stub)
        s.prefill_span("answer",rest+ends[1],"stub" if rest else "exploration")
        large_prefill_ms=(ms if cold else 0)+milliseconds(begin,now())
        large_task_tokens=len(task_ids)+len(ends[1])
        large_feedback_tokens=len(rest)
        large_prefill_tokens=(len(prefix) if cold else 0)+large_task_tokens+large_feedback_tokens
        t=now()
        ids,_=decode(s,lt,cap)
        large_decode_ms=milliseconds(t,now())
        raw,v,ver_ms=grade(task,lt,ids)
        verify_wall_ms+=ver_ms
        attempts.append(dict(model="large",verdict=asdict(v),output=raw,
                             output_tokens=len(ids),hit_code_cap=len(ids)==cap))
        del s
    elapsed=milliseconds(start,now())
    return dict(task=task.name,arm=arm,passed_all=v.full_pass,tests_passed=v.passed,
                tests_total=v.total,escalated=escalated,total_wall_ms=elapsed,
                small_ms=small_ms,large_prefill_ms=large_prefill_ms,
                large_decode_ms=large_decode_ms,cache_load_ms=cache_load_ms,
                large_prefill_tokens=large_prefill_tokens,large_task_and_frame_tokens=large_task_tokens,
                large_feedback_tokens=large_feedback_tokens,
                peak_mlx_memory_gb=mx.get_peak_memory()/1e9,
                rollback_ms=rollback_ms,verifier_wall_ms=verify_wall_ms,
                first_small_attempt=first,attempts=attempts,failure_stub=stub)


def render(data):
    rows=data["rows"]
    n=len(set(r["task"] for r in rows))
    lines=["# Paper 3, Experiment B", "",
      "| Arm | Pass | Escalated | Mean wall (s) | Mean large prefill (ms)* | Mean large prefill tokens* | Peak MLX GB |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        seq=[r for r in rows if r["arm"]==arm]
        big=[r for r in seq if r["large_prefill_tokens"]]
        if not seq: continue
        lines.append(f"| {arm} | {sum(r['passed_all'] for r in seq)}/{len(seq)} | "
            f"{sum(r['escalated'] for r in seq)}/{len(seq)} | "
            f"{mean(r['total_wall_ms'] for r in seq)/1000:.2f} | "+
            (f"{mean(r['large_prefill_ms'] for r in big):.1f} | {mean(r['large_prefill_tokens'] for r in big):,.0f} | " if big else "N/A | N/A | ")+
            f"{max(r['peak_mlx_memory_gb'] for r in seq):.2f} |")
    lines+=["","* Conditional on a large-model call. Wall time includes normal cache loads and isolated pytest, not warm-cache creation or model startup. Memory includes both resident models.","",
            "| Task | 4B attempt 1 | Small only | Large only | Naive | C2 | C2 vs naive / large |",
            "|---|---:|---:|---:|---:|---:|---|"]
    def score(r): return (int(r["passed_all"]),r["tests_passed"])
    def relation(a,b): return "beat" if score(a)>score(b) else "matched" if score(a)==score(b) else "behind"
    for task in TASKS:
        trial={r["arm"]:r for r in rows if r["task"]==task.name}
        if len(trial)!=len(ARMS): continue
        f=trial["small_only"]["first_small_attempt"]["tests_passed"]
        scores=" | ".join(f"{trial[a]['tests_passed']}/{trial[a]['tests_total']}" for a in ARMS)
        lines.append(f"| {task.name} | {f}/{trial['small_only']['tests_total']} | {scores} | "
                     f"{relation(trial['c2_escalation'],trial['naive_escalation'])} / "
                     f"{relation(trial['c2_escalation'],trial['large_only'])} |")
    lines+=["","C2 reuses a separately precomputed 30B cache, not 4B KV tensors. Its prefill includes the task and frame as well as the short stub. The comparison changes both transcript content and cache reuse, so it does not isolate either effect. Naive retains the full verifier text with volatile paths, durations, and memory addresses normalized. Large-only is a one-shot baseline, not an accuracy upper bound."]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--small-snapshot",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("results/paper3/exp_b_escalation_mlx.json"))
    p.add_argument("--limit",type=int,default=10)
    p.add_argument("--max-code-tokens",type=int,default=1024)
    a=p.parse_args()
    isolation_preflight()
    selected=TASKS[:a.limit]
    assert all(verify(t,t.reference).full_pass for t in selected)
    small,st=load(a.small_snapshot)
    large,lt=load(snapshot_path())
    # Keep the full notebook entries. Target approx. 8,192 prompt tokens.
    notes=repository_notes()
    notes=st.decode(encode(st,notes)[:8168])
    sp,se=frames(st,notes)
    lp,le=frames(lt,notes)
    assert sp==lp and 8000<=len(sp)<=8300,(len(sp),len(lp))
    prefix=sp
    models=(small,large)
    names=((SMALL,a.small_snapshot.name),(MODEL,REVISION))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    paths=[a.output.parent/name for name in ("small-warm.safetensors","large-warm.safetensors")]
    metadata=[dict(model=m,revision=r,prefix_sha256=id_hash(prefix),mlx=version("mlx"),mlx_lm=version("mlx-lm")) for m,r in names]
    prewarm=[]
    for m,t,c,md,ending in zip(models,(st,lt),paths,metadata,(se,le)):
        s,ms=state_for(m,prefix)
        stime=now()
        tmp=c.with_suffix(".tmp.safetensors")
        save_prompt_cache(str(tmp),s.cache,md)
        tmp.replace(c)
        save_ms=milliseconds(stime,now())
        check=encode(t,spec(selected[0])+INSTRUCTION)+ending
        expected=np.array(s.prefill_span("check",check),dtype=np.float32)
        del s
        warm,load_ms=state_for(m,prefix,c,md)
        observed=np.array(warm.prefill_span("check",check),dtype=np.float32)
        assert np.array_equal(expected,observed),float(np.max(np.abs(expected-observed)))
        del warm
        gc.collect()
        mx.clear_cache()
        prewarm.append(dict(**md,file=c.name,prefill_ms=ms,save_ms=save_ms,
                            smoke_load_ms=load_ms,file_bytes=c.stat().st_size,bit_identical_logits=True))
        print(f"Verified warm cache: {md['model']} {len(prefix)} tokens",flush=True)
    data=dict(prefix_tokens=len(prefix),prefix_sha256=id_hash(prefix),models=prewarm,
              max_code_tokens=a.max_code_tokens,temperature=0.0,enable_thinking=False,
              fixtures={t.name:hashlib.sha256((spec(t)+t.suite).encode()).hexdigest() for t in selected},
              rows=[])
    for i,t in enumerate(selected):
        first=None
        # Deterministic rotating order limits systematic first/last arm advantages.
        for arm in ARMS[i%4:]+ARMS[:i%4]:
            r=run_trial(t,arm,models,(st,lt),prefix,(se,le),paths,metadata,a.max_code_tokens)
            if r["first_small_attempt"]:
                f=r["first_small_attempt"]
                if first is not None:
                    assert (f["ids_sha256"],f["tests_passed"])==first,"first-attempt parity failed"
                first=(f["ids_sha256"],f["tests_passed"])
            data["rows"].append(r)
            tmp=a.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
            tmp.replace(a.output)
            print(t.name,arm,r["tests_passed"],f"{r['total_wall_ms']/1000:.2f}s",flush=True)
    report=render(data)
    a.output.with_suffix(".md").write_text(report)
    print(report)
    print("SHA-256",hashlib.sha256(a.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
