"""Paper 3, Experiment B-v2. Load the original model-specific cache files read-only."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean

import mlx.core as mx
from mlx_lm import load
import numpy as np

from experiments.paper3.exp_b_escalation_mlx import (
    INSTRUCTION, TASKS, clean_output, decode, encode, extract, failure_stub, frames,
    grade, id_hash, isolation_preflight, milliseconds, now, repository_notes,
    snapshot_path, spec, state_for, verify,
)

ARMS = ("large_only","naive_escalation","c2_stub","clean_warm","c2_promote")
V1_SHA256 = "565713815a94481be3697ac9dbedb29c5f996363930cd3c9f6df6a1b48b545e8"
ROOT = Path("results/paper3")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run_trial(task,arm,models,tokens,prefix,ends,paths,metadata,cap):
    small,large=models
    st,lt=tokens
    mx.clear_cache()
    mx.reset_peak_memory()
    start=now()
    small_ms=large_prefill_ms=large_decode_ms=cache_load_ms=0.0
    rollback_ms=verify_wall_ms=audit_ms=0.0
    large_prefill_tokens=large_task_tokens=large_feedback_tokens=0
    escalated=False
    stub=None
    handoff=None
    promoted=False
    large_prompt_sha256=large_logits_sha256=None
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
                             output_tokens=len(ids),ids_sha256=id_hash(ids),hit_code_cap=len(ids)==cap))
        if not v.full_pass and arm in ("c2_stub","c2_promote","clean_warm"):
            t=now()
            s.rollback_to(checkpoint)
            assert s.ids==prefix+task_ids
            rollback_ms=milliseconds(t,now())
            if arm=="c2_stub" or (arm=="c2_promote" and 2*v.passed>=v.total):
                stub=failure_stub(lt,v)
            if arm=="c2_promote" and stub is not None:
                code=extract(raw)
                if code is None:
                    raise AssertionError("positive test credit without extractable code")
                promoted=True
                fence=chr(96)*3
                handoff=(f"\nThe prior verified draft passed {v.passed}/{v.total} public tests. "
                         f"Preserve working behavior while fixing the verified failures.\n{fence}python\n{code}{fence}\n"
                         +stub)
        del s
        gc.collect()
        mx.clear_cache()
        escalated=not v.full_pass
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
        elif promoted:
            rest=encode(lt,handoff)
        elif arm=="c2_stub":
            rest=encode(lt,stub)
        s.prefill_span("answer",rest+ends[1],"stub" if rest else "exploration")
        prefill_done=now()
        large_prompt_sha256=id_hash(s.ids)
        large_logits_sha256=hashlib.sha256(np.array(s.logits,dtype=np.float32).tobytes()).hexdigest()
        audit_ms=milliseconds(prefill_done,now())
        large_prefill_ms=(ms if cold else 0)+milliseconds(begin,prefill_done)
        large_task_tokens=len(task_ids)+len(ends[1])
        large_feedback_tokens=len(rest)
        large_prefill_tokens=(len(prefix) if cold else 0)+large_task_tokens+large_feedback_tokens
        t=now()
        ids,_=decode(s,lt,cap)
        large_decode_ms=milliseconds(t,now())
        raw,v,ver_ms=grade(task,lt,ids)
        verify_wall_ms+=ver_ms
        attempts.append(dict(model="large",verdict=asdict(v),output=raw,
                             output_tokens=len(ids),ids_sha256=id_hash(ids),hit_code_cap=len(ids)==cap))
        del s
    elapsed=milliseconds(start,now())-audit_ms
    return dict(task=task.name,arm=arm,passed_all=v.full_pass,tests_passed=v.passed,
                tests_total=v.total,escalated=escalated,total_wall_ms=elapsed,
                small_ms=small_ms,large_prefill_ms=large_prefill_ms,
                large_decode_ms=large_decode_ms,cache_load_ms=cache_load_ms,
                large_prefill_tokens=large_prefill_tokens,large_task_and_frame_tokens=large_task_tokens,
                large_feedback_tokens=large_feedback_tokens,
                peak_mlx_memory_gb=mx.get_peak_memory()/1e9,
                rollback_ms=rollback_ms,verifier_wall_ms=verify_wall_ms,
                first_small_attempt=first,attempts=attempts,failure_stub=stub,
                handoff=handoff,promoted=promoted,large_prompt_sha256=large_prompt_sha256,
                large_logits_sha256=large_logits_sha256)


def save(data,output):
    pending=output.with_suffix(".tmp")
    pending.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    pending.replace(output)


def compare_task(rows):
    a={r["arm"]:r for r in rows}
    reference=a["large_only"]
    parity={}
    for arm in ("clean_warm","c2_promote"):
        r=a[arm]
        if not r["escalated"] or r["promoted"]:
            continue
        matched=tuple(r[k]==reference[k] for k in ("large_prompt_sha256","large_logits_sha256"))
        same=(r["attempts"][-1]["ids_sha256"],r["tests_passed"])==(
            reference["attempts"][-1]["ids_sha256"],reference["tests_passed"])
        assert all(matched) and same, (r["task"],arm,matched,same)
        parity[arm]=dict(prompt=True,logits=True,output=True,tests=True)
    return parity


def render(data):
    rows=data["rows"]
    table=["# Paper 3, Experiment B-v2: Handoff content", "",
           "| Arm | Full passes | Tests passed | Mean wall (s) | Mean 30B prefill (ms) | Mean 30B prefill tokens |",
           "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        r=[x for x in rows if x["arm"]==arm]
        called=[x for x in r if x["large_prefill_tokens"]]
        table.append(f"| {arm} | {sum(x['passed_all'] for x in r)}/{len(r)} | "
            f"{sum(x['tests_passed'] for x in r)}/{sum(x['tests_total'] for x in r)} | "
            f"{mean(x['total_wall_ms'] for x in r)/1000:.2f} | "
            + (f"{mean(x['large_prefill_ms'] for x in called):,.1f} | "
               f"{mean(x['large_prefill_tokens'] for x in called):,.0f} |" if called else "n/a | n/a |"))
    table+=["","Prefill averages are conditional on calling the 30B; wall time includes pytest and cache loads. "
            "Each warm arm reuses the original 30B cache. Naive is the only cold replay.",
            "", "| Task | 4B first | 30B only | Naive | Stub | Clean warm | Promote | Promote route |",
            "|---|---:|---:|---:|---:|---:|---:|---|"]
    for t in TASKS:
        a={r["arm"]:r for r in rows if r["task"]==t.name}
        if not a: continue
        r=a["c2_promote"]
        route="draft + stub" if r["promoted"] else "clean warm" if r["escalated"] else "4B solved"
        scores=" | ".join(f"{a[k]['tests_passed']}/{a[k]['tests_total']}" for k in ARMS)
        table.append(f"| {t.name} | {r['first_small_attempt']['tests_passed']}/{r['tests_total']} | {scores} | {route} |")
    table+=["","Clean warm intentionally withholds all failed 4B content. On escalations, its 30B prompt, logits, output IDs and test scores must match direct warm 30B. Promotion is a joint intervention (draft plus stub versus neither); its outcome does not isolate draft effects on tasks that never receive a promoted draft."]
    return "\n".join(table)+"\n"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=ROOT/"exp_b_v2_handoff_mlx.json")
    p.add_argument("--task")
    args=p.parse_args()
    source=ROOT/"exp_b_escalation_mlx.json"
    assert sha(source)==V1_SHA256
    base=json.loads(source.read_text())
    tasks=[t for t in TASKS if not args.task or t.name==args.task]
    assert tasks
    fixtures={t.name:hashlib.sha256((spec(t)+t.suite).encode()).hexdigest() for t in tasks}
    assert all(base["fixtures"][t]==h for t,h in fixtures.items())
    arms_to_v1={"large_only":"large_only","naive_escalation":"naive_escalation","c2_stub":"c2_escalation"}
    old={(r["task"],r["arm"]):r for r in base["rows"]}
    isolation_preflight()
    assert all(verify(t,t.reference).full_pass for t in tasks)
    assert base["max_code_tokens"]==1024
    snapshots=[Path.home()/".cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit/snapshots"/base["models"][0]["revision"],
               snapshot_path()]
    assert all(p.name==m["revision"] for p,m in zip(snapshots,base["models"]))
    (small,st),(large,lt)=map(load,snapshots)
    notes=st.decode(encode(st,repository_notes())[:8168])
    prefix,se=frames(st,notes)
    lp,le=frames(lt,notes)
    assert prefix==lp and len(prefix)==base["prefix_tokens"]==8176 and id_hash(prefix)==base["prefix_sha256"]
    paths=[ROOT/m["file"] for m in base["models"]]
    metadata=[{k:m[k] for k in ("model","revision","prefix_sha256","mlx","mlx_lm")} for m in base["models"]]
    assert all(c.stat().st_size==m["file_bytes"] for c,m in zip(paths,base["models"]))
    checksums={c.name:sha(c) for c in paths}
    print("Reusing original 8,176-token caches",checksums,flush=True)
    data=dict(source_json_sha256=V1_SHA256,cache_sha256=checksums,prefix_tokens=len(prefix),
              prefix_sha256=id_hash(prefix),fixtures=fixtures,models=metadata,max_code_tokens=1024,
              temperature=0.0,enable_thinking=False,rows=[],matched_warm={})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        saved=json.loads(args.output.read_text())
        assert all(saved[k]==v for k,v in data.items() if k not in ("rows","matched_warm"))
        data=saved
    for i,t in enumerate(tasks):
        existing={r["arm"]:r for r in data["rows"] if r["task"]==t.name}
        old_first=old[t.name,"small_only"]["first_small_attempt"]
        for arm in ARMS[i%5:]+ARMS[:i%5]:
            if arm in existing: continue
            r=run_trial(t,arm,(small,large),(st,lt),prefix,(se,le),paths,metadata,1024)
            if r["first_small_attempt"] is not None:
                assert all(r["first_small_attempt"][k]==old_first[k] for k in ("ids_sha256","tests_passed"))
            if arm in arms_to_v1:
                prior=old[t.name,arms_to_v1[arm]]
                r["v1_baseline_output_and_score_match"] = (r["attempts"][-1]["output"],r["tests_passed"])==(
                    prior["attempts"][-1]["output"],prior["tests_passed"])
            data["rows"].append(r)
            existing[arm]=r
            save(data,args.output)
            print(t.name,arm,f"{r['tests_passed']}/{r['tests_total']}",
                  f"{r['total_wall_ms']/1000:.2f}s","promoted" if r["promoted"] else "",flush=True)
        data["matched_warm"][t.name]=compare_task(existing.values())
        save(data,args.output)
    assert len(data["rows"])==len({(r["task"],r["arm"]) for r in data["rows"]})==len(tasks)*5
    assert checksums=={c.name:sha(c) for c in paths} and sha(source)==V1_SHA256
    report=render(data)
    args.output.with_suffix(".md").write_text(report)
    print(report)
    print("SHA-256",sha(args.output))


if __name__=="__main__":
    main()
