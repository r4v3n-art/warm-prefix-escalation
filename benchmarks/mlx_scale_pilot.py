"""Local MLX scale pilot; compare matching final token IDs, not just prompt text."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import statistics
import time

from huggingface_hub.constants import HF_HUB_CACHE
import mlx.core as mx
from mlx_lm import load
import numpy as np

from benchmarks.constraint_fixtures import segments
from kv_reanchor.mlx_backend import MLXVerifierKVState

MODEL = "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit"
REVISION = "6e302ea604ad9ab206367e2c501d1571023e7b6d"
MODES = ("Oracle", "A", "B", "C2")
GIB = 1024**3


def snapshot_path():
    return Path(HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION


def now():
    mx.synchronize()
    return time.perf_counter()


def milliseconds(a, b):
    return (b - a) * 1_000


def id_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def score(text, expected):
    normalized = text.strip()
    fields = [v.strip().lower() for v in normalized.splitlines()[0].split(",")] if normalized else []
    valid = len(fields) == 5 and all(re.fullmatch(r"[a-z0-9?]+", v) for v in fields)
    hits = [a == b for a, b in zip(fields, expected)] if valid else [False]*5
    field_tags = []
    for i, name in enumerate(("module", "owner", "format", "seal")):
        tag = ("malformed" if not valid else "correct" if hits[i] else "omitted" if fields[i] == "?"
               else "label_echo" if fields[i] == name else "wrong")
        field_tags.append(tag)
    return dict(format_valid=valid, exact_fields=sum(hits[:4]), all_constraints=all(hits[:4]),
                correct_candidate=hits[4], joint_success=all(hits), field_tags=field_tags)


def distribution_metrics(oracle, logits):
    identical = oracle.tobytes() == logits.tobytes()
    d = float(np.max(np.abs(oracle-logits)))
    if identical:
        return 0.0, d, True
    def log_softmax(x):
        shifted = x - x.max()
        return shifted - np.log(np.exp(shifted).sum(dtype=np.float32))
    lp, lq = log_softmax(oracle), log_softmax(logits)
    return max(0.0,float(np.sum(np.exp(lp)*(lp-lq),dtype=np.float64))),d,False


def evaluate(model, tok, d, mode, chunk_tokens, ref):
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    s = MLXVerifierKVState(model, chunk_tokens=chunk_tokens)
    origin = now()
    cut_ms, repair_ms, post_branch_ms = None, None, None
    if mode == "B":
        # Exactly the Prototype 1 lossy control: reset/rebuild time only.
        for key in ("system", "summary", "stub", "query"):
            s.prefill_span(key, d[key])
        ready = now()
        repair_ms = milliseconds(origin,ready)
        prompt_ids = d["system"]+d["summary"]+d["stub"]+d["query"]
    else:
        s.prefill_span("pinned",d["pinned"],"spec",pinned=True)
        checkpoint = s.checkpoint()
        if mode != "Oracle":
            s.prefill_span("dead",d["dead"])
        boundary = now() if mode != "Oracle" else None
        if mode == "C2":
            s.rollback_to(checkpoint)
            after_cut = now()
            assert s.checkpoint() == checkpoint and s.ids == d["pinned"]
            cut_ms = milliseconds(boundary,after_cut)
        if mode != "A":
            s.prefill_span("stub",d["stub"],"stub")
        s.prefill_span("valid",d["valid"])
        s.prefill_span("query",d["query"])
        ready = now()
        if boundary is not None:
            post_branch_ms = milliseconds(boundary,ready)
        if mode == "C2":
            repair_ms = post_branch_ms
        prompt_ids = d["pinned"]+(d["dead"] if mode=="A" else d["stub"])+d["valid"]+d["query"]
    assert s.ids == prompt_ids and s.checkpoint() == len(prompt_ids)
    oracle_ids = d["pinned"]+d["stub"]+d["valid"]+d["query"]
    logits = np.array(s.logits,dtype=np.float32)
    if not np.isfinite(logits).all():
        raise RuntimeError("non-finite logits")
    ids,stop = s.generate(28, tok.eos_token_ids)
    output = tok.decode(ids, skip_special_tokens=True)
    now()
    if ref is None:
        ref = logits, ids, stop
    kl,diff,equal = distribution_metrics(ref[0],logits)
    row = dict(mode=mode, expected=d["answer"], output=output, generated_ids=ids, stop_token=stop,
        **score(output,d["answer"]), oracle_final_token_ids_match=prompt_ids==oracle_ids,
        output_match=(ids,stop)==ref[1:], bit_identical_logits=equal, kl=kl, max_abs_logit_diff=diff,
        prompt_tokens=len(prompt_ids), prompt_ids_sha256=id_hash(prompt_ids),
        rollback_ms=cut_ms, repair_to_query_ms=repair_ms, post_branch_to_query_ms=post_branch_ms,
        total_prefill_ms=milliseconds(origin,ready), peak_mlx_gib=mx.get_peak_memory()/GIB,
        prefix_reprefill_tokens=0 if mode=="C2" else None)
    del s.cache,s
    mx.clear_cache()
    return row,ref


def summarize(rows):
    out={}
    for mode in MODES:
        group=[r for r in rows if r["mode"]==mode]
        kl=[r["kl"] for r in group]
        aggregate=lambda key:sum(r[key] for r in group)
        def median(key):
            numbers=[r[key] for r in group if r[key] is not None]
            return statistics.median(numbers) if numbers else None
        out[mode]=dict(trials=len(group), all_constraints=aggregate("all_constraints"),
            exact_fields=aggregate("exact_fields"), candidates=aggregate("correct_candidate"),
            joint_success=aggregate("joint_success"), matches=aggregate("output_match"),
            bit_identical=aggregate("bit_identical_logits"), kl_mean=statistics.mean(kl),
            kl_median=statistics.median(kl), kl_max=max(kl),
            max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in group),
            median_rollback_ms=median("rollback_ms"), median_repair_to_query_ms=median("repair_to_query_ms"),
            median_post_branch_to_query_ms=median("post_branch_to_query_ms"),
            median_total_prefill_ms=median("total_prefill_ms"),
            peak_mlx_gib=max(r["peak_mlx_gib"] for r in group),
            field_tags={t:sum(r["field_tags"].count(t) for r in group)
                        for t in ("correct","omitted","label_echo","wrong","malformed")})
    return out


def markdown(meta, rows, summary, sha):
    ms=lambda x: "n/a" if x is None else f"{x:.1f}"
    lines=["# Step 2: MLX online rollback scale pilot","",
      f"`{meta['model']}` @ `{meta['revision']}`; {meta['device']['device_name']}; "
      f"{meta['trace_tokens']:,} full trace tokens; {meta['chunk_tokens']}-token chunks; inference entirely local.",
      "",
      "| Mode | All constraints | Exact fields | Candidate | Joint | Output match | Bit-identical logits | KL mean / median / max | Max logit Δ | Cut / repair-to-query / total ms | Peak MLX GiB |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode,s in summary.items():
        n=s["trials"]
        lines.append(f"| {mode} | {s['all_constraints']}/{n} | {s['exact_fields']}/{4*n} | "
          f"{s['candidates']}/{n} | {s['joint_success']}/{n} | {s['matches']}/{n} | {s['bit_identical']}/{n} | "
          f"{s['kl_mean']:.6g} / {s['kl_median']:.6g} / {s['kl_max']:.6g} | {s['max_abs_logit_diff']:.6g} | "
          f"{ms(s['median_rollback_ms'])} / {ms(s['median_repair_to_query_ms'])} / {ms(s['median_total_prefill_ms'])} | {s['peak_mlx_gib']:.3f} |")
    lines += ["","B is the prewritten lossy control from Prototype 1: its total only times the rebuilt cache, not preceding exploration or generating a summary. A has no repair; C2 total includes the discarded branch. "
        "Oracle and C2 use identical surviving IDs and segment boundaries. Cut only changes logical cache offsets; retained allocation can contain the unreachable old tail. "
        "Peak MLX allocation includes evaluated weights and generation, not total system RAM.",
        "", "Per-task cells: fields / candidate correct / first-token KL / full-output match.","",
        "| Task | Oracle | A | B | C2 |","|---|---|---|---|---|"]
    for t in sorted({r["task"] for r in rows}):
        m={r["mode"]:r for r in rows if r["task"]==t}
        cells=[f"{x['exact_fields']}/4 · {'yes' if x['correct_candidate'] else 'no'} · {x['kl']:.6g} · "
               f"{'yes' if x['output_match'] else 'no'}" for x in [m[k] for k in MODES]]
        lines.append(f"| {t:02} {m['Oracle']['expected'][0]} | "+" | ".join(cells)+" |")
    return "\n".join(lines+["",f"JSON SHA-256: `{sha}`",""])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trace-tokens",type=int,default=16384)
    p.add_argument("--chunk-tokens",type=int,choices=(512,1024),default=512)
    p.add_argument("--tasks",type=int,choices=range(1,11),default=10)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 4096 <= a.trace_tokens <=32768:
        p.error("trace depth must be between 4,096 and 32,768")
    a.out.mkdir(parents=True,exist_ok=False)
    mx.set_default_device(mx.gpu)
    mx.random.seed(18125)
    path=snapshot_path()
    model,tok,config=load(path,return_config=True,lazy=False)
    model.eval()
    mx.eval(model.parameters())
    probe=MLXVerifierKVState(model,chunk_tokens=a.chunk_tokens)
    n_layers=len(probe.cache)
    del probe
    meta=dict(model=MODEL,revision=REVISION,device=mx.device_info(),trace_tokens=a.trace_tokens,
        chunk_tokens=a.chunk_tokens,mlx=version("mlx"),mlx_lm=version("mlx-lm"),seed=18125,
        cache_layers=n_layers,cache_trimmable=True, cache_class="KVCache",
        quantization=config.get("quantization"), segment_lengths={})
    print(json.dumps(meta),flush=True)
    rows=[]
    for i in range(a.tasks):
        d=segments(tok,i,a.trace_tokens)
        meta["segment_lengths"][i+1]={k:len(d[k]) for k in ("pinned","dead","stub","valid","query")}
        ref=None
        for mode in MODES:
            row,ref=evaluate(model,tok,d,mode,a.chunk_tokens,ref)
            row["task"]=i+1
            rows.append(row)
            with (a.out/"trials.jsonl").open("a") as f:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            print(f"{i+1:02} {mode} fields={row['exact_fields']}/4 candidate={row['correct_candidate']} "
                  f"kl={row['kl']:.6g} bit-identical={row['bit_identical_logits']} "
                  f"prefill_ms={row['total_prefill_ms']:.1f} peak={row['peak_mlx_gib']:.3f} GiB",flush=True)
    summary=summarize(rows)
    dest=a.out/"results.json"
    tmp=a.out/"results.tmp"
    tmp.write_text(json.dumps(dict(metadata=meta,summary=summary,rows=rows),indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)
    report=markdown(meta,rows,summary,hashlib.sha256(dest.read_bytes()).hexdigest())
    (a.out/"RESULTS_MLX.md").write_text(report)
    print(report,flush=True)


if __name__=="__main__":
    main()
