"""Matched-token online rollback vs. retroactive splice on 10 frozen fixtures."""
import argparse
import gc
import hashlib
import json
import re
import statistics as stats
import time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as hf_version

from benchmarks.needle_and_deadend_bench import MODEL, REVISION
from benchmarks.constraint_fixtures import segments
from kv_reanchor import VerifierKVState
from kv_reanchor.cache_ops import get_kv

MODES = ("Oracle", "A", "C1", "C1-matched", "C2")
DEPTH = 4096
VK_LAYERS = (0, 17, 35)


def mark():
    torch.cuda.synchronize()
    return time.perf_counter()


def decode_and_score(model, tok, s, answer):
    eos = model.generation_config.eos_token_id
    stop = set([] if eos is None else [eos] if isinstance(eos, int) else eos)
    generated = s.generate(28, stop)
    terminal_token = int(s.logits.argmax().item()) if len(generated) < 28 else None
    output = tok.decode(generated, skip_special_tokens=True)
    fields = [v.strip().lower() for v in output.strip().splitlines()[0].split(",")] if output.strip() else []
    valid = len(fields) == 5 and all(re.fullmatch(r"[a-z0-9?]+", v) for v in fields)
    hits = [a == b for a, b in zip(fields, answer)] if valid else [False] * 5
    return dict(output=output, generated_ids=generated, terminal_token=terminal_token,
                format_valid=valid, exact_fields=sum(hits[:4]), all_constraints=all(hits[:4]),
                correct_candidate=hits[4])


def id_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def run_mode(model, tok, data, mode, ref):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = mark()
    s = VerifierKVState(model)
    s.prefill_span("pinned", data["pinned"], "spec", pinned=True)
    checkpoint = s.checkpoint()
    if mode == "C1-matched":
        # Put the same stub before the branch, so deletion yields the exact Oracle
        # sequence while the retained candidate table still attends to the branch.
        s.prefill_span("stub", data["stub"], "stub")
    if mode != "Oracle":
        s.prefill_span("dead", data["dead"])
    if mode in ("C1", "C1-matched"):
        s.prefill_span("valid", data["valid"])
    repair_start = mark() if mode.startswith("C") else None
    surgery_end = None
    if mode.startswith("C1"):
        s.excise("dead")
        surgery_end = mark()
    elif mode == "C2":
        s.rollback_to(checkpoint)
        assert s.checkpoint() == checkpoint and s.ids == data["pinned"]
        surgery_end = mark()
    if mode in ("Oracle", "C1", "C2"):
        s.prefill_span("stub", data["stub"], "stub")
    if mode not in ("C1", "C1-matched"):
        s.prefill_span("valid", data["valid"])
    s.prefill_span("query", data["query"])
    end = mark()
    oracle_ids = data["pinned"] + data["stub"] + data["valid"] + data["query"]
    expected_ids = {
        "A": data["pinned"] + data["dead"] + data["valid"] + data["query"],
        "C1": data["pinned"] + data["valid"] + data["stub"] + data["query"],
    }.get(mode, oracle_ids)
    assert s.ids == expected_ids and s.checkpoint() == len(expected_ids)

    logits = s.logits.cpu()
    window = s.registry["valid"]
    # Compare only the retained table values after deletion, before any generation.
    values = {i: get_kv(s.cache, i)[1][..., window.start:window.end, :].float().cpu()
              for i in VK_LAYERS}
    score = decode_and_score(model, tok, s, data["answer"])
    mark()
    base = ref or dict(logits=logits, values=values, score=score)
    p, q = base["logits"].double().log_softmax(-1), logits.double().log_softmax(-1)
    row = dict(mode=mode, expected=data["answer"], **score,
        whole_output_match=all(score[k] == base["score"][k] for k in ("generated_ids","terminal_token")),
        prompt_ids_sha256=id_hash(s.ids[:len(expected_ids)]), oracle_token_match=expected_ids == oracle_ids,
        logit_bit_identical=torch.equal(logits, base["logits"]),
        kl_clean_to_mode=max(0.0, (p.exp()*(p-q)).sum().item()),
        max_abs_logit_diff=(logits-base["logits"]).abs().max().item(),
        downstream_v_max_diff={i: (values[i]-base["values"][i]).abs().max().item() for i in VK_LAYERS},
        surgery_ms=None if surgery_end is None else (surgery_end-repair_start)*1000,
        post_checkpoint_to_query_ms=None if repair_start is None else (end-repair_start)*1000,
        full_prefill_ms=(end-start)*1000, pinned_prefix_reprefill_tokens=0,
        prompt_tokens=len(expected_ids),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    del s.cache, s
    torch.cuda.empty_cache()
    return row, base


def summarize(rows):
    out = {}
    for mode in MODES:
        rr = [r for r in rows if r["mode"] == mode]
        kl = [r["kl_clean_to_mode"] for r in rr]
        med = lambda k: stats.median(r[k] for r in rr) if rr[0][k] is not None else None
        out[mode] = dict(trials=len(rr), constraints=sum(r["all_constraints"] for r in rr),
            fields=sum(r["exact_fields"] for r in rr), correct=sum(r["correct_candidate"] for r in rr),
            matches=sum(r["whole_output_match"] for r in rr), identical_logits=sum(r["logit_bit_identical"] for r in rr),
            kl_mean=stats.mean(kl), kl_median=stats.median(kl), kl_max=max(kl),
            max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in rr),
            median_surgery_ms=med("surgery_ms"), median_post_to_query_ms=med("post_checkpoint_to_query_ms"),
            median_full_prefill_ms=med("full_prefill_ms"),
            max_allocated_gib=max(r["peak_allocated_gib"] for r in rr),
            max_reserved_gib=max(r["peak_reserved_gib"] for r in rr))
    return out


def report(summary, rows, sha):
    fmt = lambda x: "n/a" if x is None else f"{x:.1f}"
    lines = [
        "# Step 1: Online KV rollback ablation",
        "",
        "A uses exactly 4,096 prompt tokens; original fixture IDs, candidate rows, and query are reused. "
        "All four ledger fields are pinned; the candidate table is downstream. "
        "C1 appends the stub after the candidate table; C1-matched preloads the stub before the branch "
        "so its surviving IDs exactly match Oracle and C2. Oracle and C2 use identical segment and chunk boundaries.",
        "",
        "| Mode | All constraints | Fields | Candidate | Oracle output | Bit-identical logits | KL mean / med / max | Max logit diff | Splice / repair-to-query / total ms | Peak alloc / reserved GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode,r in summary.items():
        n=r["trials"]
        lines.append(f"| {mode} | {r['constraints']}/{n} | {r['fields']}/{4*n} | {r['correct']}/{n} | "
            f"{r['matches']}/{n} | {r['identical_logits']}/{n} | {r['kl_mean']:.6g} / {r['kl_median']:.6g} / "
            f"{r['kl_max']:.6g} | {r['max_abs_logit_diff']:.6g} | {fmt(r['median_surgery_ms'])} / "
            f"{fmt(r['median_post_to_query_ms'])} / {fmt(r['median_full_prefill_ms'])} | "
            f"{r['max_allocated_gib']:.3f} / {r['max_reserved_gib']:.3f} |")
    lines += ["", "Timings are medians with CUDA synchronization, before decoding. Repair-to-query starts immediately before the cut, "
              "so C1 already has downstream KV at that point; C2 does not. Total includes the rejected branch where applicable. "
              "VRAM peaks include weights and decoding. Output match uses the full greedy token sequence and stop token, not parsed fields.",
              "", "## Per-task first-token KL (nats) / whole-output match",
              "", "| Task | Oracle | A | C1 | C1-matched | C2 |", "|---|---:|---:|---:|---:|---:|"]
    for task in sorted({r["task"] for r in rows}):
        rr={r["mode"]:r for r in rows if r["task"]==task}
        cells=[f"{rr[m]['kl_clean_to_mode']:.6g} / {'yes' if rr[m]['whole_output_match'] else 'no'}" for m in MODES]
        lines.append(f"| {task:02d} ({rr['Oracle']['expected'][0]}) | " + " | ".join(cells) + " |")
    lines += ["", "Matched C1 can retain branch-conditioned keys as well as values; the comparison does not identify V as the sole cause. "
              "Per-task downstream V differences for layers 0, 17, and 35 are in the JSON.", "", f"JSON SHA-256: `{sha}`"]
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("artifacts-online-rollback"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(18125)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    free,total=torch.cuda.mem_get_info()
    if free < 8.5 * 2**30:
        raise RuntimeError(f"Lower than 8.5 GiB free ({free/2**30:.2f}); leaving existing workloads untouched")
    tok=AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                              dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")
    rows=[]
    meta=dict(model=MODEL, revision=REVISION, seed=18125, trace_tokens=DEPTH, chunk_tokens=512,
        dtype="bfloat16", torch=torch.__version__, transformers=hf_version, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), gpu_total_bytes=total, gpu_free_before_load_bytes=free,
        sdpa_backends=["FLASH_ATTENTION","EFFICIENT_ATTENTION","CUDNN_ATTENTION"], segment_lengths={})
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
        for i in range(10):
            data=segments(tok,i)
            meta["segment_lengths"][i+1]={k:len(data[k]) for k in ("pinned","stub","dead","valid","query")}
            ref=None
            for mode in MODES:
                row,ref=run_mode(model,tok,data,mode,ref)
                row["task"]=i+1
                rows.append(row)
                with (args.out/"trials.jsonl").open("a") as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
                print(f"{i+1:02d} {mode} KL={row['kl_clean_to_mode']:.6g} match={row['whole_output_match']}",flush=True)
    summary=summarize(rows)
    artifact=json.dumps(dict(metadata=meta, summary=summary, rows=rows), indent=2, allow_nan=False)+"\n"
    target=args.out/"results.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(artifact)
    temp.replace(target)
    md=report(summary,rows,hashlib.sha256(target.read_bytes()).hexdigest())
    (args.out/"RESULTS_ABLATION.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
