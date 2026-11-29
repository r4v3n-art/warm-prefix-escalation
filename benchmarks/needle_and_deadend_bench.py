"""Offline single-GPU BF16 benchmark. No model calls leave this process."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import statistics
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as hf_version

from kv_reanchor import VerifierKVState
from benchmarks.constraint_fixtures import FIXTURES, QUERY, SYSTEM, build_task

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

def new_state(model, data, kind):
    s = VerifierKVState(model)
    s.prefill_span("system", data["system"], "system", pinned=True)
    if kind == "summary":
        s.prefill_span("summary", data["summary"])
    else:
        s.prefill_span("spec", data["spec"], "spec", pinned=True)
        if kind == "dirty":
            s.prefill_span("dead", data["dead"])
        s.prefill_span("invariants", data["invariants"], "verified_invariant", pinned=True)
    return s


def tail_probe(model):
    s = VerifierKVState(model)
    prefix = [17,25,32,47,55,88,30,19] * 16
    s.prefill_span("p",prefix,"system",pinned=True)
    exact = s.logits.clone()
    s.prefill_span("tail",[22,25,66,99]*16)
    s.excise("tail")
    assert torch.equal(s.logits,exact)
    actual = s.prefill_span("read",[20])
    del s
    clean = VerifierKVState(model)
    clean.prefill_span("p",prefix)
    assert torch.equal(clean.logits,exact)
    assert torch.equal(clean.prefill_span("read",[20]),actual)


def synchronized_ms(start):
    torch.cuda.synchronize()
    return (time.perf_counter()-start)*1000


def capture_answer(model, tokenizer, s, expected):
    eos = model.generation_config.eos_token_id
    stop = [] if eos is None else [eos] if isinstance(eos,int) else eos
    output = tokenizer.decode(s.generate(28,stop),skip_special_tokens=True).strip()
    fields = [x.strip().lower() for x in output.splitlines()[0].split(",")] if output else []
    valid = len(fields)==5 and all(re.fullmatch(r"[a-z0-9?]+",v) for v in fields)
    hits = [a==b for a,b in zip(fields,expected)] if valid else [False]*5
    return dict(output=output,retained_fields=sum(hits[:4]),constraint_pass=all(hits[:4]),
                task_pass=hits[4],format_valid=valid)


def clean_oracle(model,data, tokenizer=None):
    torch.cuda.synchronize()
    start = time.perf_counter()
    s = new_state(model,data,"clean")
    s.prefill_span("stub",data["stub"],"stub")
    s.prefill_span("query",data["query"])
    elapsed = synchronized_ms(start)
    logits = s.logits.cpu()
    scored = capture_answer(model,tokenizer,s,data["answer"]) if tokenizer is not None else None
    del s.cache, s
    return logits,elapsed,scored


def run_mode(model, tokenizer, data, mode, oracle):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    origin = time.perf_counter()
    s = new_state(model,data,"summary" if mode == "B" else "dirty")
    prefill_ms = synchronized_ms(origin)
    start = time.perf_counter()
    if mode=="C":
        span = s.registry["dead"]
        s.excise_and_stub(span.start,span.end,data["stub"])
    else:
        s.prefill_span("stub",data["stub"],"stub")
    surgery_ms = synchronized_ms(start) if mode=="C" else None
    s.prefill_span("query",data["query"])
    before_decode_ms = synchronized_ms(origin)
    logits = s.logits.cpu()
    n = s.cache.get_seq_length()
    outcome = capture_answer(model,tokenizer,s,data["answer"])
    e2e = synchronized_ms(origin)
    p, q = oracle.double().log_softmax(-1), logits.double().log_softmax(-1)
    if mode=="C":
        assert n == sum(map(len,(data["system"],data["spec"],data["invariants"],data["stub"],data["query"])))
    stats = dict(mode=mode, context_tokens=n, **outcome,
                 kl_clean_to_mode=max(0,(p.exp()*(p-q)).sum().item()),
                 prefill_history_ms=prefill_ms,surgery_and_stub_ms=surgery_ms,
                 before_decode_ms=before_decode_ms,end_to_end_ms=e2e,
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    del s.cache, s
    torch.cuda.empty_cache()
    return stats


def summarize(rows):
    out = []
    for m in "ABC":
        group = [r for r in rows if r["mode"]==m]
        if not group:
            continue
        avg = lambda k: statistics.mean(r[k] for r in group)
        med = lambda k: statistics.median(r[k] for r in group)
        out.append(dict(mode=m, trials=len(group), all_constraints=sum(r["constraint_pass"] for r in group),
                     exact_fields=sum(r["retained_fields"] for r in group), final_accuracy=sum(r["task_pass"] for r in group),
                     valid_outputs=sum(r["format_valid"] for r in group), clean_kl_mean=avg("kl_clean_to_mode"),
                     clean_kl_median=med("kl_clean_to_mode"), history_prefill_ms=med("prefill_history_ms"),
                     clean_full_prefill_ms=med("clean_full_prefill_ms"),
                     splice_stub_ms=med("surgery_and_stub_ms") if m=="C" else None,
                     ready_ms=med("before_decode_ms"),
                     peak_allocated_gib=max(r["peak_allocated_gib"] for r in group),
                     peak_reserved_gib=max(r["peak_reserved_gib"] for r in group)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("artifacts"))
    parser.add_argument("--depth",type=int,default=4096)
    parser.add_argument("--tasks",type=int,default=10,choices=range(1,11))
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if not 4096<=args.depth<=12288:
        parser.error("depth must be in [4096,12288]")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.smoke and any((args.out / name).exists() for name in ("trials.jsonl","results.json")):
        parser.error("output already contains a benchmark; use a fresh --out directory")
    torch.set_num_threads(2)
    torch.manual_seed(18125)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    free,total = torch.cuda.mem_get_info()
    print(f"CUDA free/total bytes: {free}/{total}",flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True,
                dtype=torch.bfloat16,attn_implementation="sdpa").eval().to("cuda")
    model_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
    print(f"{MODEL} {REVISION} {model_bytes} CUDA parameter bytes",flush=True)
    metadata = dict(model=MODEL,revision=REVISION,depth=args.depth,torch=torch.__version__,
        transformers=hf_version,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        gpu_total_bytes=total,gpu_free_before_load_bytes=free,model_bytes=model_bytes,dtype="bfloat16",
        backends=["FLASH_ATTENTION","EFFICIENT_ATTENTION","CUDNN_ATTENTION"])
    rows, oracle_rows = [], []
    with torch.inference_mode(), sdpa_kernel([SDPBackend.FLASH_ATTENTION,
                                          SDPBackend.EFFICIENT_ATTENTION,SDPBackend.CUDNN_ATTENTION]):
        tail_probe(model)
        print("Real-model BF16 trailing deletion: bit-identical logits and next appended token",flush=True)
        if args.smoke:
            return
        for i in range(args.tasks):
            data = build_task(tokenizer,i,args.depth)
            oracle, clean_ms, _ = clean_oracle(model,data)
            for m in "ABC":
                row = run_mode(model,tokenizer,data,m,oracle)
                row.update(task=i+1,expected=data["answer"],clean_full_prefill_ms=clean_ms)
                rows.append(row)
                with (args.out/"trials.jsonl").open("a") as f:
                    f.write(json.dumps(row)+"\n")
                print(f"task {i+1:02} {m} constraints={row['retained_fields']}/4 "
                      f"correct={row['task_pass']} KL={row['kl_clean_to_mode']:.6g} "
                      f"peak={row['peak_allocated_gib']:.3f} GiB",flush=True)
        # Separate, untimed greedy oracle diagnostic: does clean context solve the task?
        for i in range(args.tasks):
            data = build_task(tokenizer,i,args.depth)
            _,_,outcome = clean_oracle(model,data,tokenizer)
            outcome.update(task=i+1,expected=data["answer"])
            oracle_rows.append(outcome)
    summary = summarize(rows)
    tmp = args.out/"results.json.tmp"
    tmp.write_text(json.dumps(dict(metadata=metadata,summary=summary,rows=rows,oracle_rows=oracle_rows),indent=2)+"\n")
    os.replace(tmp,args.out/"results.json")
    print("mode | strict constraints | exact fields | final answer | valid format | mean KL | "
          "splice+stub ms | clean re-prefill ms | max allocated/reserved GiB")
    for r in summary:
        t=r["trials"]
        splice = "-" if r["splice_stub_ms"] is None else f"{r['splice_stub_ms']:.1f}"
        print(f"{r['mode']} | {r['all_constraints']}/{t} | {r['exact_fields']}/{4*t} | "
              f"{r['final_accuracy']}/{t} | {r['valid_outputs']}/{t} | {r['clean_kl_mean']:.6g} | "
              f"{splice} | {r['clean_full_prefill_ms']:.1f} | "
              f"{r['peak_allocated_gib']:.3f}/{r['peak_reserved_gib']:.3f}")


if __name__ == "__main__":
    main()
