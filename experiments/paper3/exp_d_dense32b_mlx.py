"""Paper 3 D: dense 32B; frozen C gate; draft vs traceback-only warm handoff."""
import argparse
from dataclasses import asdict
import fcntl
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from statistics import mean

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import save_prompt_cache
import numpy as np

from benchmarks.coding_tasks_p3 import TASKS, TIERS
from experiments.paper3.exp_b_escalation_mlx import (
    INSTRUCTION, clean_output, decode, encode, extract, failure_stub, frames,
    grade, id_hash, isolation_preflight, milliseconds, now, repository_notes, spec, state_for,
)
from experiments.paper3.exp_c_closed_loop_mlx import (
    CAP, EARLY, ROOT, atomic_text, decode_early, save, score_pair, sha,
)

RICH = "c2_early_abort_rich_stub"
EARLY_ARMS = (EARLY,RICH)
ARMS = ("large_only","naive_escalation",*EARLY_ARMS)
C_SHA = "bb0a75139dcf5b45e00401f988005054d2329eb534e010b0099ddbf2fe902c9d"
SMALL_REV = "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25"
DENSE_REV = "bcaaf7f538adf166c1080a2befdb4f6019f66639"
SMALL_MODEL = "mlx-community/Qwen3-4B-4bit"
DENSE_MODEL = "mlx-community/Qwen3-32B-4bit"
SMALL_SHA = "88614bd1d6eec8e4a4120cca6aff9e95e359bed26cb2cbb333aa4e630eda93aa"
D_OUTPUT = ROOT/"exp_d_dense32b_mlx.json"
STACK = re.compile(r"^(?:solution\.py|test_solution\.py):\d+(?:: in \w+)?(?:\s*:\s*[A-Za-z]+(?:Error|Exception))?$")
VERIFIER_LINE = re.compile(r"^(?:E\s{2,}|FAILED test_solution\.py::)")


def normalized_trace(verdict, source):
    """Keep public failure locations and diagnostics, never transcript/source excerpts."""
    draft = {x.strip() for x in source.splitlines() if len(x.strip()) >= 5}
    def no_source(line):
        line = line.strip().replace(chr(96), "'")
        return not any(x in line for x in draft)
    out = [f"Verified public pytest result: {verdict.passed}/{verdict.total} passed."]
    out.extend(name+f" [{verdict.tests[name]['status']}]"
               for name in sorted(verdict.tests) if verdict.tests[name]["status"] != "passed")
    for raw in clean_output(verdict.output).splitlines():
        line = raw.strip()
        if STACK.fullmatch(line) or VERIFIER_LINE.match(line):
            line = re.sub(r"^E\s+", "", line)
            if no_source(line) and line not in out:
                out.append(line)
    return "\n".join(out)


def rich_stub(tok, verdict, raw):
    body = "\n[VERIFIED PYTEST TRACEBACK]\n"+normalized_trace(verdict,extract(raw) or raw)
    directive = "\nUse the verified failures to implement the original task.\n"
    ids = encode(tok,body)
    while len(encode(tok,body+directive))>300:
        ids = ids[:min(280,len(ids)-1)]
        body = tok.decode(ids).rstrip("\ufffd")
    return body+directive


def frozen_thresholds(c):
    out = {}
    folds = c["fold_thresholds"]
    assert len(folds)==5 and c["cv_seed"]==3107
    all_tasks = {t.name for t in TASKS}
    for f in folds:
        heldout, training = set(f["held_out_tasks"]), set(f["train_tasks"])
        assert len(heldout)==8 and len(training)==32 and not (heldout & training)
        assert heldout|training==all_tasks and not heldout.intersection(out)
        for name in heldout:
            out[name] = (f["fold"],f["tau"])
    assert set(out)==all_tasks
    return out


def run_trial(task, arm, models, toks, prefix, ends, paths, metadata, fold, tau):
    small,large = models
    st,lt = toks
    mx.clear_cache()
    mx.reset_peak_memory()
    start = now()
    small_ms = large_prefill_ms = large_decode_ms = cache_load_ms = 0.
    verifier_wall_ms = rollback_ms = audit_ms = 0.
    large_prefill_tokens = 0
    abort = None
    first = None
    raw = handoff = stub = large_prompt = large_logits = None
    escalated = promoted = rich = False
    rich_tokens = 0
    margins,attempts = [],[]
    if arm != "large_only":
        t = now()
        s,ms = state_for(small,prefix,paths[0],metadata[0])
        cache_load_ms += ms
        task_ids = encode(st,spec(task)+INSTRUCTION)
        s.prefill_span("task",task_ids,"spec",pinned=True)
        checkpoint = s.checkpoint()
        s.prefill_span("answer-1",ends[0])
        if arm in EARLY_ARMS:
            ids,margins,abort = decode_early(s,st,CAP,tau)
        else:
            ids,_ = decode(s,st,CAP)
        small_ms = milliseconds(t,now())
        h = id_hash(ids)
        if abort is None:
            raw,v,ms = grade(task,st,ids)
            verifier_wall_ms += ms
            first = dict(ids_sha256=h,tests_passed=v.passed)
            attempts.append(dict(model="small",ids_sha256=h,output_tokens=len(ids),
                                 verdict=asdict(v),output=raw,hit_code_cap=len(ids)==CAP))
        else:
            attempts.append(dict(model="small",ids_sha256=h,output_tokens=len(ids),
                                 verdict=None,hit_code_cap=False))
        escalated = abort is not None or not v.full_pass
        if escalated and arm in EARLY_ARMS:
            t = now()
            s.rollback_to(checkpoint)
            assert s.ids == prefix+task_ids
            rollback_ms = milliseconds(t,now())
            if abort is None and 2*v.passed >= v.total and arm == RICH:
                rich = True
                handoff = rich_stub(lt,v,raw)
                rich_tokens = len(lt.encode(handoff, add_special_tokens=False))
            elif abort is None and 2*v.passed >= v.total:
                code = extract(raw)
                assert code is not None
                promoted = True
                stub = failure_stub(lt,v)
                fence = chr(96)*3
                handoff = (f"\nThe prior verified draft passed {v.passed}/{v.total} public tests. "
                           f"Preserve working behavior while fixing the verified failures.\n{fence}python\n{code}{fence}\n"
                           +stub)
        del s
        gc.collect()
        mx.clear_cache()
    if arm == "large_only" or escalated:
        cold = arm == "naive_escalation"
        s,ms = state_for(large,prefix,None if cold else paths[1],metadata[1])
        if not cold:
            cache_load_ms += ms
        t = now()
        task_ids = encode(lt,spec(task)+INSTRUCTION)
        s.prefill_span("task",task_ids,"spec",pinned=True)
        rest = []
        if cold:
            log = clean_output(v.output or f"Verifier status: {v.status}")
            transcript = raw+"\n\n$ pytest -q --tb=short test_solution.py\n"+log
            rest = encode(lt,"\nPrevious 4B attempt and raw pytest output:\n"+transcript+
                          "\nCorrect the implementation.\n")
        elif promoted or rich:
            rest = encode(lt,handoff)
        s.prefill_span("answer",rest+ends[1],"stub" if rest else "exploration")
        prefill_done = now()
        large_prefill_ms = (ms if cold else 0)+milliseconds(t,prefill_done)
        large_prefill_tokens = (len(prefix) if cold else 0)+len(task_ids)+len(rest)+len(ends[1])
        large_prompt = id_hash(s.ids)
        large_logits = sha256(np.array(s.logits,dtype=np.float32).tobytes()).hexdigest()
        audit_ms = milliseconds(prefill_done,now())
        t = now()
        ids,_ = decode(s,lt,CAP)
        large_decode_ms = milliseconds(t,now())
        raw,v,ms = grade(task,lt,ids)
        verifier_wall_ms += ms
        attempts.append(dict(model="large",ids_sha256=id_hash(ids),output_tokens=len(ids),
                             verdict=asdict(v),output=raw,hit_code_cap=len(ids)==CAP))
        del s
    return dict(task=task.name,tier=TIERS[task.name],arm=arm,passed_all=v.full_pass,
                tests_passed=v.passed,tests_total=v.total,early_aborted=abort is not None,
                abort_token_pos=abort,escalated=escalated,promoted=promoted,
                total_wall_ms=milliseconds(start,now())-audit_ms,small_ms=small_ms,
                large_prefill_ms=large_prefill_ms,large_decode_ms=large_decode_ms,
                cache_load_ms=cache_load_ms,large_prefill_tokens=large_prefill_tokens,
                rich_stub_used=rich,rich_stub_tokens=rich_tokens,rich_stub=handoff if rich else None,
                verifier_wall_ms=verifier_wall_ms,rollback_ms=rollback_ms,
                peak_mlx_memory_gb=mx.get_peak_memory()/1e9,
                first_small_attempt=first,attempts=attempts,margin_trace=margins,
                threshold_fold=fold if arm in EARLY_ARMS else None,
                threshold_tau=tau if arm in EARLY_ARMS else None, failure_stub=stub,
                large_prompt_sha256=large_prompt,large_logits_sha256=large_logits)


def snapshot(model, rev):
    return Path.home()/".cache/huggingface/hub"/("models--"+model.replace("/","--"))/"snapshots"/rev


def verify_large_cache(large, tok, prefix, end, path, meta):
    cold, prefill_ms = state_for(large,prefix)
    if not path.exists():
        pending = path.with_suffix(".tmp.safetensors")
        save_prompt_cache(str(pending),cold.cache,meta)
        pending.replace(path)
    task = TASKS[0]
    ids = encode(tok,spec(task)+INSTRUCTION)
    def prompt(s):
        s.prefill_span("task",ids,"spec",pinned=True)
        return np.array(s.prefill_span("answer",end),dtype=np.float32)
    a = prompt(cold)
    del cold
    gc.collect()
    mx.clear_cache()
    warm, load_ms = state_for(large,prefix,path,meta)
    b = prompt(warm)
    del warm
    assert np.array_equal(a,b) and a.tobytes()==b.tobytes(), float(np.max(np.abs(a-b)))
    gc.collect()
    mx.clear_cache()
    return dict(task=task.name,bit_identical_logits=True,sha256=sha(path),
                logits_sha256=sha256(a.tobytes()).hexdigest(),
                cold_prefix_ms=prefill_ms, warm_load_ms=load_ms)


def audit_trial(row,c_small,c_early):
    arm = row["arm"]
    if row["first_small_attempt"] is not None:
        assert row["first_small_attempt"]==c_small["first_small_attempt"]
        row["experiment_c_small_attempt_match"] = True
    if arm in EARLY_ARMS:
        fields=("abort_token_pos","early_aborted","threshold_fold","threshold_tau","margin_trace","escalated")
        assert all(row[f]==c_early[f] for f in fields), (row["task"],arm)
        assert row["attempts"][0]["ids_sha256"]==c_early["attempts"][0]["ids_sha256"]
        row["experiment_c_live_gate_match"] = True
        if arm==EARLY:
            assert row["promoted"]==c_early["promoted"]
        else:
            assert row["rich_stub_used"]==c_early["promoted"] and not row["promoted"]
            assert 0 <= row["rich_stub_tokens"] <= 300


def audit_task(a):
    direct = a["large_only"]
    for arm in EARLY_ARMS:
        r = a[arm]
        if r["escalated"] and not (r["promoted"] or r["rich_stub_used"]):
            assert all(r[k]==direct[k] for k in ("large_logits_sha256","large_prompt_sha256","passed_all"))
            assert score_pair(r)==score_pair(direct)
        if not r["escalated"]:
            assert r["passed_all"] and r["large_prefill_tokens"]==0
    p,r = (a[k] for k in EARLY_ARMS)
    if not p["promoted"]:
        assert score_pair(p)==score_pair(r) and p["large_prompt_sha256"]==r["large_prompt_sha256"]


def render(data):
    rows = data["rows"]
    all_arms = ("small_only [C reference]",*ARMS)
    by = {k:[r for r in rows if r["arm"]==k] for k in ARMS}
    by[all_arms[0]] = data["small_only_reference"]
    md = ["# Paper 3, Experiment D: Dense 32B escalation","",
          "| Arm | Full passes / 40 | Tests / 240 | Aborts / 40 | Escalated / 40 | Mean wall (s) | Mean 4B (s) | Mean 32B prefill (ms) | Mean 32B prefill tokens | Peak MLX GB |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def agg(rr):
        return sum(r["passed_all"] for r in rr),sum(r["tests_passed"] for r in rr),mean(r["total_wall_ms"] for r in rr)/1000
    for k in all_arms:
        rr=by[k]
        n,tests,wall=agg(rr)
        calls=[r for r in rr if r["large_prefill_tokens"]]
        l = (f"{mean(r['large_prefill_ms'] for r in calls):,.1f} | {mean(r['large_prefill_tokens'] for r in calls):,.1f}" if calls else "n/a | n/a")
        md.append(f"| {k} | {n} | {tests} | {sum(r['early_aborted'] for r in rr)} | {sum(r['escalated'] for r in rr)} | "
                  f"{wall:.3f} | {mean(r['small_ms'] for r in rr)/1000:.3f} | {l} | {max(r['peak_mlx_memory_gb'] for r in rr):.2f} |")
    md += ["","Wall includes both cache loads, MLX work, rollback, cleanup and subprocess verification. "
           "Large prefill is conditional on calling 32B and excludes warm cache loading. "
           "Peak GB is the maximum MLX tracked allocation across an arm, not system RAM usage; both models are resident for the live run.",
           "", "| Tier | Dense 32B only | Early + promote | Early + rich traceback |","|---|---:|---:|---:|"]
    for tier in ("legacy","easy","medium","hard"):
        vals=[]
        for arm in ("large_only",*EARLY_ARMS):
            rr=[r for r in by[arm] if r["tier"]==tier]
            count,tests,wall=agg(rr)
            vals.append(f"{count}/{len(rr)} solves · {tests}/{sum(r['tests_total'] for r in rr)} tests · {wall:.2f}s")
        md.append(f"| {tier} | "+" | ".join(vals)+" |")
    md += ["","| Task | Dense 32B | Naive | C2 promote | C2 traceback | Early handoff |","|---|---:|---:|---:|---:|---|"]
    for t in data["tasks"]:
        a={r["arm"]:r for r in rows if r["task"]==t}
        r=a[RICH]
        handoff = (f"abort at {r['abort_token_pos']}" if r["early_aborted"] else
                   f"partial: traceback {r['rich_stub_tokens']} tokens" if r["rich_stub_used"] else
                   "clean warm" if r["escalated"] else "4B solved")
        md.append(f"| {t} | "+" | ".join(str(a[k]["tests_passed"])+"/6" for k in ARMS)+f" | {handoff} |")
    md += ["", "Frozen Experiment C thresholds; no refit. Draft-plus-stub and traceback-only "
           "are evaluated on the same cases and same warm 32B prefix. Traceback retains failed public test names and diagnostic lines; "
           "draft source is omitted. Public-test correctness and same-cohort comparisons do not establish external generalization."]
    for arm in EARLY_ARMS:
        for ref in ("large_only","naive_escalation"):
            a,b=agg(by[arm]),agg(by[ref])
            md.append(f"- {arm} versus {ref}: {a[0]-b[0]:+d} solves, {a[1]-b[1]:+d} tests, {a[2]-b[2]:+.3f}s mean wall.")
    return "\n".join(md)+"\n"


def main(args):
    cp = ROOT/"exp_c_closed_loop_mlx.json"
    ps = ROOT/"small-warm.safetensors"
    pl = ROOT/"large32b-warm.safetensors"
    assert sha(cp)==C_SHA and sha(ps)==SMALL_SHA
    c = json.loads(cp.read_text())
    assert len(c["rows"])==200 and c["max_code_tokens"]==CAP and c["temperature"]==0 and not c["enable_thinking"]
    assert c["tasks"]==[t.name for t in TASKS]
    assert c["fixtures"]=={t.name:sha256((spec(t)+t.suite+t.reference).encode()).hexdigest() for t in TASKS}
    source = {(r["task"],r["arm"]):r for r in c["rows"]}
    thresholds = frozen_thresholds(c)
    isolation_preflight()
    sp = snapshot(SMALL_MODEL,SMALL_REV)
    dp = args.large_snapshot or snapshot(DENSE_MODEL,DENSE_REV)
    assert sp.is_dir() and dp.is_dir()
    small,st = load(sp)
    large,lt = load(dp)
    assert large.model_type=="qwen3" and len(large.model.layers)==64
    notes = st.decode(encode(st,repository_notes())[:8168])
    prefix,se = frames(st,notes)
    lp,le = frames(lt,notes)
    assert lp==prefix and len(prefix)==8176 and id_hash(prefix)==c["prefix_sha256"]
    metadata = [dict(model=name,revision=revision,prefix_sha256=id_hash(prefix),mlx=version("mlx"),mlx_lm=version("mlx-lm"))
                for name,revision in ((SMALL_MODEL,sp.name),(DENSE_MODEL,dp.name))]
    saved = json.loads(args.output.read_text()) if args.output.exists() else None
    if saved:
        assert pl.is_file() and sha(pl)==saved["dense_warm"]["sha256"]
    check = verify_large_cache(large,lt,prefix,le,pl,metadata[1])
    print("Dense 32B warm cache parity confirmed.",check,flush=True)
    tasks = [t for t in TASKS if args.task is None or args.task==t.name]
    assert tasks
    data = dict(source_c_sha256=C_SHA,small_cache_sha256=SMALL_SHA,
        dense_warm=check,models=metadata,max_code_tokens=CAP,temperature=0.,enable_thinking=False,
        prefix_sha256=id_hash(prefix),prefix_tokens=len(prefix),fold_thresholds=c["fold_thresholds"],
        tasks=[t.name for t in tasks], fixtures=c["fixtures"],
        small_only_reference=[source[t.name,"small_only"] for t in tasks],rows=[])
    if saved:
        assert all(saved[k]==v for k,v in data.items() if k not in ("rows","dense_warm"))
        assert all(check[k]==saved["dense_warm"][k] for k in ("sha256","logits_sha256","bit_identical_logits"))
        data = saved
    else:
        save(args.output,data)
    rows = data["rows"]
    seen = {(r["task"],r["arm"]):r for r in rows}
    assert len(seen)==len(rows) and set(seen)<={(t.name,a) for t in tasks for a in ARMS}
    for i,t in enumerate(tasks):
        fold,tau = thresholds[t.name]
        shift = i % len(ARMS)
        for arm in ARMS[shift:]+ARMS[:shift]:
            key = (t.name,arm)
            if key in seen:
                audit_trial(seen[key],source[t.name,"small_only"],source[t.name,EARLY])
                continue
            r = run_trial(t,arm,(small,large),(st,lt),prefix,(se,le),(ps,pl),metadata,fold,tau)
            audit_trial(r,source[t.name,"small_only"],source[t.name,EARLY])
            seen[key] = r
            available = {a:seen[t.name,a] for a in ARMS if (t.name,a) in seen}
            if len(available)==len(ARMS):
                audit_task(available)
            rows.append(r)
            save(args.output,data)
            print(f"{len(rows):03}/{len(tasks)*4} {t.name} {arm} {r['tests_passed']}/6 "
                  f"{r['total_wall_ms']/1000:.2f}s abort={r['abort_token_pos']}",flush=True)
        audit_task({a:seen[t.name,a] for a in ARMS})
    assert len(rows)==len(seen)==len(tasks)*len(ARMS)
    assert sha(cp)==C_SHA and sha(ps)==SMALL_SHA and sha(pl)==check["sha256"]
    if not args.task:
        report=render(data)
        atomic_text(args.output.with_suffix(".md"),report)
        print(report)
    print("SHA-256",sha(args.output),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--large-snapshot",type=Path)
    p.add_argument("--output",type=Path,default=D_OUTPUT)
    p.add_argument("--task")
    args=p.parse_args()
    if args.task and args.output.resolve()==D_OUTPUT.resolve():
        p.error("one-task smoke must use a separate output path")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Lock globally because the shared dense cache is created at most once.
    with (ROOT/"exp_d_dense32b_mlx.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
