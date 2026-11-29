"""Paper 3 A: frozen prefill snapshots and greedy token confidence."""
import argparse
from dataclasses import asdict
from hashlib import sha256,file_digest
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.qwen3 import create_attention_mask
import numpy as np

from benchmarks.coding_tasks_p3 import TASKS, LEGACY, TIERS
from experiments.paper3.exp_a_scoring import evaluate, features, DEPTHS, SEED
from experiments.paper3.exp_b_escalation_mlx import (
    spec, INSTRUCTION, encode, frames, repository_notes, id_hash, state_for,
    grade, isolation_preflight,
)

ROOT=Path("results/paper3")
BASE_SHA="565713815a94481be3697ac9dbedb29c5f996363930cd3c9f6df6a1b48b545e8"
CACHE_SHA="88614bd1d6eec8e4a4120cca6aff9e95e359bed26cb2cbb333aa4e630eda93aa"


def digest(path):
    with path.open("rb") as f: return file_digest(f,"sha256").hexdigest()


def instrument_prefill(s, frame, layers):
    model=s.model
    inner=model.model
    inputs=mx.array(frame,dtype=mx.int32)[None,:]
    h=inner.embed_tokens(inputs)
    mask=create_attention_mask(h,s.cache[0])
    saved={}
    for i,(layer,cache) in enumerate(zip(inner.layers,s.cache),1):
        h=layer(h,mask,cache)
        for d,k in layers.items():
            if i==k: saved[d]=h[0,-1].astype(mx.float32)
    h=inner.norm(h)
    # Same full frame LM-head shape as the original Qwen3 _forward path.
    head=inner.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    s._latest=head(h)[0,-1].astype(mx.float32)
    mx.eval([c.state for c in s.cache],s.logits,list(saved.values()))
    s.ids.extend(frame)
    s.checkpoint()
    return {d:np.array(v,dtype=np.float32) for d,v in saved.items()}


def instrument_decode(s,tok,cap):
    ids=[]; trace=[]; decision_entropy=[]
    eos=None
    for _ in range(cap):
        logits=s.logits
        pick=mx.argmax(logits)
        normalizer=mx.logsumexp(logits)
        logp=logits-normalizer
        ent=-mx.sum(mx.exp(logp)*logp)
        top=mx.sort(mx.topk(logits,5))
        vals=mx.stack([top[-1]-normalizer,top[-1]-top[-2],ent,normalizer-mx.mean(top)])
        mx.eval(vals,pick)
        token=pick.item()
        a,b,c,d=map(float,vals.tolist())
        decision_entropy.append(c)
        if token in tok.eos_token_ids:
            eos=token
            break
        trace.append(dict(token_id=token,top1_logp=a,margin=b,entropy=c,topk_conf=d))
        ids.append(token)
        s._forward([token])
    return ids,trace,decision_entropy,eos


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def render(d):
    rows=d["rows"]
    outcomes=lambda rr:[sum(x["tests_passed"] in band for x in rr) for band in ([6],range(3,6),range(3))]
    out=["# Paper 3, Experiment A", "",
         "| Task tier | Full pass (6/6) | Partial (3–5/6) | Dead end (0–2/6) |",
         "|---|---:|---:|---:|"]
    for tier in ("legacy","easy","medium","hard","all"):
        rr=rows if tier=="all" else [r for r in rows if r["tier"]==tier]
        out.append(f"| {tier} | "+" | ".join(map(str,outcomes(rr)))+" |")
    out+=["","Five-fold stratified out-of-fold metrics. Each cell: **AUROC / F1 / ROC TPR at FPR ≤ 0.20**.",
          "", "| Signal | Dead end | Failed full pass |","|---|---:|---:|"]
    targets=list(d["cross_validation"].values())
    names=next((list(a["signals"]) for a in targets if "signals" in a),[])
    for n in names:
        lab=n.replace("hidden_","Hidden ").replace("_C","% · C=").replace("_w"," · w=").replace("_full"," · full").replace("_64"," · first 64").replace("_128"," · first 128")
        cells=[]
        for a in targets:
            m=a.get("signals",{}).get(n)
            cells.append(f"{m['auroc']:.3f} / {m['f1_oof']:.3f} / {m['roc_tpr_at_fpr20']:.3f}" if m else "n/a")
        out.append(f"| {lab} | "+" | ".join(cells)+" |")
    for t,v in d["cross_validation"].items():
        if v.get("error"): out+=["",f"{t}: {v['error']} (positive={v['positive']}, negative={v['negative']})."]
    out+=["","Higher risk = lower window confidence/margin/log-probability, higher entropy or longer prompt. "
          "Window aggregation uses emitted tokens only; for a trace shorter than the window, use its available mean; "
          "empty traces are imputed from the training-fold median only. Entropy baselines include the EOS decision where present, matching Experiment B. "
          "Scaler, ridge probe and F1 threshold are fit on training folds only. The low-FPR ROC summary is descriptive on held-out scores, not a deployable threshold. "
          "Actual held-out TPR/FPR from the separately train-calibrated thresholds are in the JSON. No C selection or fitting on test folds. "
          "Full-trace scores are hindsight diagnostics, not early signals. This is a small heterogeneous convenience cohort; rankings among the many signals need independent validation.",
          "",
          "DeepConf inspiration: Jiawei Zhao et al., [Deep Think with Confidence](https://jiaweizzhao.github.io/deepconf/static/pdfs/deepconf_arxiv.pdf). This pilot uses greedy top-5 confidence, not its full sampling/early-stop system."]
    return "\n".join(out)+"\n"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=ROOT/"exp_a_capability_probe_mlx.json")
    p.add_argument("--hidden",type=Path,default=ROOT/"exp_a_hidden_states.npz")
    args=p.parse_args()
    base_file=ROOT/"exp_b_escalation_mlx.json"
    assert digest(base_file)==BASE_SHA
    base=json.loads(base_file.read_text())
    assert base["max_code_tokens"]==1024 and base["enable_thinking"] is False
    refs=json.loads((ROOT/"exp_a_preflight.json").read_text())
    assert len(refs)==40 and refs=={t.name:sha256((spec(t)+t.suite+t.reference).encode()).hexdigest() for t in TASKS}
    start=base["models"][0]
    warm=ROOT/start["file"]
    assert digest(warm)==CACHE_SHA
    meta={k:start[k] for k in ("model","revision","prefix_sha256","mlx","mlx_lm")}
    snapshot=Path.home()/".cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit/snapshots"/meta["revision"]
    model,tok=load(snapshot)
    notes=tok.decode(encode(tok,repository_notes())[:8168])
    prefix,frame=frames(tok,notes)
    assert len(prefix)==base["prefix_tokens"]==8176 and id_hash(prefix)==base["prefix_sha256"]
    assert model.model_type=="qwen3" and len(frame)<=512
    n=len(model.model.layers)
    # Nearest completed layer, one-based.
    layers={d:(d*n+50)//100 for d in DEPTHS}
    assert len(set(layers.values()))==len(layers)
    isolation_preflight()
    old={r["task"]:r["first_small_attempt"] for r in base["rows"] if r["arm"]=="small_only"}
    data=dict(model=meta,source_json_sha256=BASE_SHA,cache_sha256=CACHE_SHA,layer_count=n,
              capture_layers=layers,fixtures=refs,prefix_tokens=len(prefix),cv_seed=SEED,
              temperature=0.,enable_thinking=False,max_code_tokens=1024,rows=[])
    cache={}
    if args.output.exists():
        existing=json.loads(args.output.read_text())
        assert all(existing[k]==v for k,v in data.items() if k not in ("rows","capture_layers"))
        assert existing["capture_layers"]=={str(k):v for k,v in layers.items()}
        data=existing
        with np.load(args.hidden) as f:
            cache={str(name):{d:f[f"depth_{d}"][i].copy() for d in DEPTHS}
                   for i,name in enumerate(f["task_names"])}
    seen=[r["task"] for r in data["rows"]]
    assert seen==[t.name for t in TASKS[:len(seen)]] and all(t in cache for t in seen)
    for t in TASKS[len(seen):]:
        mx.clear_cache()
        task_ids=encode(tok,spec(t)+INSTRUCTION)
        ref,_=state_for(model,prefix,warm,meta)
        ref.prefill_span("task",task_ids,"spec",pinned=True)
        oracle=np.array(ref.prefill_span("answer",frame),dtype=np.float32)
        del ref
        s,_=state_for(model,prefix,warm,meta)
        s.prefill_span("task",task_ids,"spec",pinned=True)
        observed=instrument_prefill(s,frame,layers)
        assert np.array_equal(oracle,np.array(s.logits,dtype=np.float32)),t.name
        ids,trace,entropy,eos=instrument_decode(s,tok,1024)
        assert len(ids)==len(trace) and len(entropy)==len(ids)+(eos is not None)
        del s
        raw,v,wall=grade(t,tok,ids)
        h=id_hash(ids)
        if t.name in old:
            assert (h,v.passed)==(old[t.name]["ids_sha256"],old[t.name]["tests_passed"]),t.name
        r=dict(task=t.name,tier=TIERS[t.name],ids_sha256=h,
               passed_all=v.full_pass,tests_passed=v.passed,tests_total=v.total,
               bit_identical_prefill_logits=True,legacy_first_attempt_match=True if t.name in old else None,
               task_token_length=len(task_ids),generated_tokens=len(ids),hit_code_cap=len(ids)==1024,
               verdict=asdict(v),output=raw,verifier_wall_ms=wall,eos_token=eos,
               decode_telemetry=trace,features=features(trace,len(task_ids),entropy))
        cache[t.name]=observed
        names=seen+[t.name]
        tmp=args.hidden.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,task_names=np.array(names),
                            **{f"depth_{d}":np.stack([cache[k][d] for k in names]) for d in DEPTHS})
        tmp.replace(args.hidden)
        data["rows"].append(r)
        save(args.output,data)
        seen=names
        print(f"{len(seen):02d}/40 {t.name} {v.passed}/{v.total} {len(ids)} tokens",flush=True)
    assert len(data["rows"])==40 and digest(warm)==CACHE_SHA
    hidden={d:np.stack([cache[t][d] for t in seen]).astype(float) for d in DEPTHS}
    data["cross_validation"]=evaluate(data["rows"],hidden)
    data["hidden_sha256"]=digest(args.hidden)
    save(args.output,data)
    report=render(data)
    args.output.with_suffix(".md").write_text(report)
    print(report)
    print("SHA-256",digest(args.output))


if __name__=="__main__":
    main()
