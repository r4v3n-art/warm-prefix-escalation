"""Paper 3 C: live early abort with fold-local calibration and frozen handoff controls."""
import argparse
from dataclasses import asdict
import fcntl
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import mlx.core as mx
from mlx_lm import load
import numpy as np

from benchmarks.coding_tasks_p3 import LEGACY, TASKS, TIERS
from experiments.paper3.exp_a_scoring import SEED, folds, operating_point, sliding
from experiments.paper3.exp_b_escalation_mlx import (
    INSTRUCTION, clean_output, decode, encode, extract, failure_stub, frames,
    grade, id_hash, isolation_preflight, milliseconds, now, repository_notes,
    snapshot_path, spec, state_for,
)
from experiments.paper3.exp_b_v2_handoff_mlx import ROOT, sha

ARMS = ("small_only", "large_only", "naive_escalation", "c2_promote", "c2_early_abort_promote")
EARLY = ARMS[-1]
CAP = 1024
WINDOW, HORIZON = 32, 64
INPUTS = {
    "exp_a_capability_probe_mlx.json": "30e699f9f86bc77344d7678f72383d85c42c39231d84fdcb61836c8adf240cd1",
    "exp_b_escalation_mlx.json": "565713815a94481be3697ac9dbedb29c5f996363930cd3c9f6df6a1b48b545e8",
    "exp_b_v2_handoff_mlx.json": "7c7b44f27b045f054878766a0e2d6a078d74fbe91384da2288e8d6425ebfaebf",
    "small-warm.safetensors": "88614bd1d6eec8e4a4120cca6aff9e95e359bed26cb2cbb333aa4e630eda93aa",
    "large-warm.safetensors": "ded70f67bbcf08e3d829eff089a91d39d0b8b637a0e48d490e01e808922c9bd6",
}
RULE = ("Fit the Experiment A operating point on training tasks only: maximize dead-end TPR "
        "at FPR <= 0.20, breaking ties toward fewer positive predictions. Risk = negative "
        "minimum 32-token mean margin through emitted token 64. Convert inclusive risk cutoff "
        "to a strict margin cutoff using nextafter toward positive infinity. Online requires "
        "a full 32-token window; EOS is not counted.")


def calibrate(a):
    rows = a["rows"]
    y = np.array([2*r["tests_passed"] < r["tests_total"] for r in rows], dtype=bool)
    assert len(y) == 40 and a["cv_seed"] == SEED
    prior = a["cross_validation"]["is_dead_end"]["signals"]["margin_w32_64"]["folds"]
    assignments, fitted = {}, []
    for i, (tr, te) in enumerate(folds(y)):
        train = [rows[j]["features"]["margin_w32_64"] for j in tr]
        risk = -np.asarray(train, dtype=np.float64)
        assert len(tr) == 32 and len(te) == 8 and np.isfinite(risk).all()
        _, cutoff = operating_point(y[tr], risk)
        cutoff = float(cutoff) if np.isfinite(cutoff) else None
        assert te.tolist() == prior[i]["test_fold"] and cutoff == prior[i]["fpr20_threshold"]
        tau = float(np.nextafter(-cutoff, np.inf)) if cutoff is not None else None
        pred = risk >= cutoff if cutoff is not None else np.zeros(len(tr), dtype=bool)
        fitted.append(dict(fold=i+1, tau=tau, risk_cutoff=cutoff,
            training_tp=int(np.sum(pred & y[tr])), training_fp=int(np.sum(pred & ~y[tr])),
            training_positives=int(np.sum(y[tr])), training_negatives=int(np.sum(~y[tr])),
            train_tasks=[rows[j]["task"] for j in tr], held_out_tasks=[rows[j]["task"] for j in te]))
        for j in te:
            assignments[rows[j]["task"]] = (i+1,tau)
    assert len(assignments) == 40
    return assignments, fitted


def crosses(margins, tau):
    return (tau is not None and WINDOW <= len(margins) <= HORIZON
            and sliding(margins[-WINDOW:], WINDOW) < tau)


def decode_early(s, tok, cap, tau):
    ids, margins = [], []
    for _ in range(cap):
        logits = s.logits
        pick = mx.argmax(logits)
        if len(ids) < HORIZON:
            top = mx.sort(mx.topk(logits, 5))  # Match Experiment A's top-2 subtraction.
            gap = top[-1]-top[-2]
            mx.eval(pick, gap)
        token = pick.item()
        if token in tok.eos_token_ids:
            break
        ids.append(token)
        if len(ids) <= HORIZON:
            margins.append(gap.item())
            if crosses(margins,tau):
                # A choice counts as emitted; never run another forward on it.
                return ids, margins, len(ids)
        s._forward([token])
    return ids,margins,None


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
    escalated = promoted = False
    margins,attempts = [],[]
    if arm != "large_only":
        t = now()
        s,ms = state_for(small,prefix,paths[0],metadata[0])
        cache_load_ms += ms
        task_ids = encode(st,spec(task)+INSTRUCTION)
        s.prefill_span("task",task_ids,"spec",pinned=True)
        checkpoint = s.checkpoint()
        s.prefill_span("answer-1",ends[0])
        if arm == EARLY:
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
        escalated = arm != "small_only" and (abort is not None or not v.full_pass)
        if escalated and arm in ("c2_promote",EARLY):
            t = now()
            s.rollback_to(checkpoint)
            assert s.ids == prefix+task_ids
            rollback_ms = milliseconds(t,now())
            if abort is None and 2*v.passed >= v.total:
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
        elif promoted:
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
                verifier_wall_ms=verifier_wall_ms,rollback_ms=rollback_ms,
                peak_mlx_memory_gb=mx.get_peak_memory()/1e9,
                first_small_attempt=first,attempts=attempts,margin_trace=margins,
                threshold_fold=fold if arm==EARLY else None,
                threshold_tau=tau if arm==EARLY else None, failure_stub=stub,
                large_prompt_sha256=large_prompt,large_logits_sha256=large_logits)


def score_pair(row):
    return row["attempts"][-1]["ids_sha256"],row["tests_passed"]


def audit_trial(row, historic, legacy, tau):
    if row["first_small_attempt"] is not None:
        first = row["first_small_attempt"]
        assert (first["ids_sha256"],first["tests_passed"]) == (historic["ids_sha256"],historic["tests_passed"])
        row["exp_a_first_attempt_match"] = True
    if row["arm"] == "large_only" and legacy is not None:
        assert score_pair(row) == score_pair(legacy)
        assert all(row[k] == legacy[k] for k in ("large_prompt_sha256","large_logits_sha256"))
        row["legacy_large_only_match"] = True
    if row["arm"] == EARLY:
        trace = historic["decode_telemetry"][:HORIZON]
        m = [r["margin"] for r in trace]
        expected = next((t for t in range(WINDOW,len(m)+1) if crosses(m[:t],tau)),None)
        stop = row["abort_token_pos"]
        assert expected == stop and row["margin_trace"] == m[:stop]
        if stop is not None:
            ids = [r["token_id"] for r in trace[:stop]]
            first = row["attempts"][0]
            assert id_hash(ids) == first["ids_sha256"] and first["verdict"] is None
        row["live_gate_matches_replay"] = True


def audit_task(rows):
    a = {r["arm"]:r for r in rows}
    if len(a) != len(ARMS):
        return
    direct = a["large_only"]
    for k in ("c2_promote",EARLY):
        r = a[k]
        if r["escalated"] and not r["promoted"]:
            assert score_pair(r) == score_pair(direct) and r["passed_all"] == direct["passed_all"]
            assert all(r[k] == direct[k] for k in ("large_prompt_sha256","large_logits_sha256"))
    if not a[EARLY]["early_aborted"]:
        r,b = a[EARLY],a["c2_promote"]
        assert score_pair(r) == score_pair(b) and r["passed_all"] == b["passed_all"]
        assert all(r[k] == b[k] for k in ("escalated","promoted","large_prompt_sha256","large_logits_sha256"))


def atomic_text(path,text):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)


def save(path,data):
    atomic_text(path,json.dumps(data,indent=2,allow_nan=False)+"\n")


def render(data):
    rows = data["rows"]
    grouped = {arm:[r for r in rows if r["arm"]==arm] for arm in ARMS}
    out = ["# Paper 3, Experiment C: Closed-loop early abort and selective promotion","",
        "| Arm | Full passes | Tests passed | Early-aborted | Escalated | Mean wall (s) | Mean 4B time (s) | Mean 30B prefill (ms) | Mean 30B prefill tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    means = {}
    for arm, rr in grouped.items():
        calls = [r for r in rr if r["large_prefill_tokens"]]
        n = len(rr)
        wall = mean(r["total_wall_ms"] for r in rr)/1000
        small = mean(r["small_ms"] for r in rr)/1000
        p = sum(r["passed_all"] for r in rr)
        tests = sum(r["tests_passed"] for r in rr)
        means[arm] = (p,tests,wall)
        fmt = (f"{mean(r['large_prefill_ms'] for r in calls):.1f} | {mean(r['large_prefill_tokens'] for r in calls):.1f}"
               if calls else "n/a | n/a")
        out.append(f"| {arm} | {p}/{n} | {tests}/{sum(r['tests_total'] for r in rr)} | {sum(r['early_aborted'] for r in rr)}/{n} | "
                   f"{sum(r['escalated'] for r in rr)}/{n} | {wall:.3f} | {small:.3f} | {fmt} |")
    out += ["","Wall includes both cache loads, MLX work, rollback, cleanup and pytest; excludes checkpoint/report/hash audit. "
            "Mean 4B time includes its cache load and excludes pytest. 30B prefill averages are conditional on using 30B, "
            "exclude warm-cache load time, and include cold prefix prefill where applicable.",
            "", "| Tier | Warm 30B only | C2 promote | Early-abort promote |",
            "|---|---|---|---|"]
    labels = ("large_only","c2_promote",EARLY)
    for tier in ("legacy","easy","medium","hard"):
        cells = []
        for arm in labels:
            rr = [r for r in grouped[arm] if r["tier"]==tier]
            cells.append(f"{sum(r['passed_all'] for r in rr)}/{len(rr)} solves, "
                         f"{sum(r['tests_passed'] for r in rr)}/{sum(r['tests_total'] for r in rr)} tests, "
                         f"{mean(r['total_wall_ms'] for r in rr)/1000:.2f}s")
        out.append(f"| {tier} | "+" | ".join(cells)+" |")
    aborts = [r for r in grouped[EARLY] if r["early_aborted"]]
    out += ["",RULE,"","| Fold | Margin cutoff (strict <) | Training TP / positives | Training FP / negatives |",
            "|---|---:|---:|---:|"]
    for f in data["fold_thresholds"]:
        tau = repr(f["tau"]) if f["tau"] is not None else "disabled"
        out.append(f"| {f['fold']} | {tau} | {f['training_tp']}/{f['training_positives']} |"
                   f" {f['training_fp']}/{f['training_negatives']} |")
    out += ["","| Task | Tier | Small only | Large only | Naive | Promote | Early promote | Live route |",
            "|---|---|---:|---:|---:|---:|---:|---|"]
    for t in data["tasks"]:
        a = {r["arm"]:r for r in rows if r["task"]==t}
        r = a[EARLY]
        route = (f"abort at {r['abort_token_pos']}" if r["early_aborted"] else "promote draft" if r["promoted"]
                 else "clean warm" if r["escalated"] else "4B passed")
        out.append(f"| {t} | {r['tier']} | "+" | ".join(str(a[k]["tests_passed"])+"/6" for k in ARMS)+f" | {route} |")
    out += ["", f"Live early aborts: {len(aborts)}; all skip the small-model verifier and use the clean warm 30B route.",
            "Thresholds are out-of-fold; the margin feature and cohort were chosen using Experiment A, so this is not external validation. "
            "Public fixture results do not establish hidden-test accuracy. Warm-cache handoff reuses the target model's own cache, never transfers small-model tensors."]
    for arm in ("large_only","naive_escalation","c2_promote"):
        c,o = means[EARLY],means[arm]
        out.append(f"- Early versus {arm}: {c[0]-o[0]:+d} solves, {c[1]-o[1]:+d} tests, {c[2]-o[2]:+.3f}s mean wall.")
    return "\n".join(out)+"\n"


def main(args):
    assert {k:sha(ROOT/k) for k in INPUTS} == INPUTS, "prior artifacts or cache drift"
    a,b,b2 = [json.loads((ROOT/k).read_text()) for k in list(INPUTS)[:3]]
    hist = {r["task"]:r for r in a["rows"]}
    legacy = {r["task"]:r for r in b2["rows"] if r["arm"]=="large_only"}
    assert set(legacy) == {t.name for t in LEGACY}
    assert list(hist) == [t.name for t in TASKS]
    fixtures = {t.name:sha256((spec(t)+t.suite+t.reference).encode()).hexdigest() for t in TASKS}
    assert a["fixtures"] == fixtures
    assert all(x["max_code_tokens"]==CAP and x["temperature"]==0. and not x["enable_thinking"] for x in (a,b,b2))
    assignments, thresholds = calibrate(a)
    tasks = [t for t in TASKS if not args.task or t.name==args.task]
    assert tasks
    data = dict(inputs_sha256=INPUTS, fixtures=fixtures, temperature=0.,enable_thinking=False,
                max_code_tokens=CAP,cv_seed=SEED,rule=RULE,fold_thresholds=thresholds,
                tasks=[t.name for t in tasks],prefix_tokens=8176,prefix_sha256=b["prefix_sha256"],rows=[])
    path = args.output
    if path.exists():
        saved = json.loads(path.read_text())
        assert all(saved[k]==v for k,v in data.items() if k!="rows")
        data = saved
    rows = data["rows"]
    seen = {(r["task"],r["arm"]):r for r in rows}
    assert len(rows)==len(seen) and set(seen) <= {(t.name,k) for t in tasks for k in ARMS}
    for t in tasks:
        fold,tau = assignments[t.name]
        for arm in ARMS:
            if (r := seen.get((t.name,arm))) is not None:
                audit_trial(r,hist[t.name],legacy.get(t.name),tau)
    isolation_preflight()
    snapshots = [Path.home()/".cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit/snapshots"/b["models"][0]["revision"],snapshot_path()]
    assert all(s.name==m["revision"] and s.is_dir() for s,m in zip(snapshots,b["models"]))
    (small,st),(large,lt) = map(load,snapshots)
    notes = st.decode(encode(st,repository_notes())[:8168])
    prefix,se = frames(st,notes)
    lp,le = frames(lt,notes)
    assert prefix==lp and len(prefix)==8176 and id_hash(prefix)==b["prefix_sha256"]
    paths = [ROOT/m["file"] for m in b["models"]]
    metadata = [{k:m[k] for k in ("model","revision","prefix_sha256","mlx","mlx_lm")} for m in b["models"]]
    for i,t in enumerate(tasks):
        fold,tau = assignments[t.name]
        global_idx = next(j for j,task in enumerate(TASKS) if task.name==t.name)
        shift = global_idx % len(ARMS)
        for arm in ARMS[shift:]+ARMS[:shift]:
            key = (t.name,arm)
            if key in seen:
                continue
            r = run_trial(t,arm,(small,large),(st,lt),prefix,(se,le),paths,metadata,fold,tau)
            audit_trial(r,hist[t.name],legacy.get(t.name),tau)
            seen[key] = r
            audit_task([seen[t.name,k] for k in ARMS if (t.name,k) in seen])
            rows.append(r)
            save(path,data)
            print(f"{len(rows):03}/{len(tasks)*5} {t.name} {arm} {r['tests_passed']}/6 "
                  f"{r['total_wall_ms']/1000:.2f}s abort={r['abort_token_pos']}",flush=True)
        audit_task([seen[t.name,k] for k in ARMS])
    assert len(rows)==len(tasks)*len(ARMS) and {k:sha(ROOT/k) for k in INPUTS}==INPUTS
    if len(tasks)==40:
        report = render(data)
        atomic_text(path.with_suffix(".md"),report)
        print(report)
    print("SHA-256",sha(path),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"exp_c_closed_loop_mlx.json")
    p.add_argument("--task",help="one-task smoke test; requires a separate --output")
    args = p.parse_args()
    if args.task and args.output == ROOT/"exp_c_closed_loop_mlx.json":
        p.error("smoke test requires a separate --output")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
