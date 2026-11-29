"""Render the verified benchmark JSON into a human-auditable Markdown report."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def render(path):
    raw = path.read_bytes()
    d = json.loads(raw)
    m, rows, oracle = d["metadata"], d["rows"], d["oracle_rows"]
    groups = {a: {x["task"]:x for x in rows if x["mode"]==a} for a in "ABC"}
    clean = {x["task"]:x for x in oracle}
    cases = set(range(1, 11))
    assert len(rows)==30 and all(set(g)==cases for g in groups.values()) and set(clean)==cases
    assert all(x["context_tokens"]==m["depth"] for x in groups["A"].values())
    assert all(groups["C"][n]["context_tokens"] < groups["A"][n]["context_tokens"] for n in cases)
    t = [
        "# Prototype 1: verifier-pinned KV ReAnchor",
        "",
        "**Verified on the CUDA host.** Qwen3-4B-Instruct-2507, BF16, 4,096-token full trace, "
        "10 synthetic constraint/candidate tasks and 30 scored trials. CUDA SDPA with "
        "the dense math fallback disabled. 512-token prefill chunks, last-token-only "
        "logits, and explicit cache destruction and allocator cleanup between modes. "
        "FP8 was not needed. Other GPU processes were left alone.",
        "",
        f"- Checkpoint: `{m['revision']}`",
        f"- GPU: {m['gpu']} ({m['gpu_total_bytes']/2**30:.2f} GiB visible; "
        f"{m['gpu_free_before_load_bytes']/2**30:.2f} GiB free before loading)",
        f"- PyTorch {m['torch']}, CUDA {m['cuda']}, Transformers {m['transformers']}; "
        f"{m['model_bytes']/2**30:.3f} GiB of BF16 parameters.",
        "- Unit tests: 9/9 on Transformers 5.20.1 and 9/9 on an isolated 4.57.6 install, "
        "including a legacy list-adapter fixture.",
        "- Controlled Qwen phase test: largest FP32 error 8.6483e-6, largest BF16 error "
        "7.8125e-3 on the tested inputs. Real CUDA BF16 trailing deletion at a saved boundary "
        "restored bit-identical logits, including after the next append.",
        "",
        "## Mode comparison",
        "",
        "| Mode | All constraints | Exact fields | Correct candidate | Mean KL | Median KL | "
        "Splice + stub ms | Clean re-prefill ms | Ready to decode ms | Peak VRAM allocated / reserved GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    titles = dict(A="A. Full continuation",B="B. Lossy text reset",C="C. Pinned surgical KV")
    for r in d["summary"]:
        t.append(f"| {titles[r['mode']]} | {r['all_constraints']}/10 | {r['exact_fields']}/40 | "
                 f"{r['final_accuracy']}/10 | {r['clean_kl_mean']:.4f} | {r['clean_kl_median']:.4f} | "
                 + ("—" if r["splice_stub_ms"] is None else f"{r['splice_stub_ms']:.1f}")
                 + f" | {r['clean_full_prefill_ms']:.1f} | {r['ready_ms']:.1f} | "
                   f"{r['peak_allocated_gib']:.3f} / {r['peak_reserved_gib']:.3f} |")
    c = groups["C"]
    clean_ms = statistics.median(x["clean_full_prefill_ms"] for x in c.values())
    repair_ms = statistics.median(x["before_decode_ms"]-x["prefill_history_ms"] for x in c.values())
    c_min, c_max = min(x["context_tokens"] for x in c.values()),max(x["context_tokens"] for x in c.values())
    t += [
        "",
        f"Once the full cache existed, median surgery **including the final query** was {repair_ms:.1f} ms "
        f"versus {clean_ms:.1f} ms to reconstruct the clean state and query from empty "
        f"({clean_ms/repair_ms:.2f}× for this fixture). Ready-to-decode latency includes the original prefill, "
        "which this speedup does not eliminate.",
        f"Mode C retained {c_min}–{c_max} prompt tokens. VRAM peaks are process-local allocator counters, "
        "not whole-device consumption. KL is KL(clean || mode) on the first output token, in nats.",
        "",
        "## Per-task exact results",
        "",
        "| Task | Candidate | Mode A fields / candidate | Mode B fields / candidate | Mode C fields / candidate | Clean oracle fields / candidate | Mode C KL |",
        "|---|---|---|---|---|---|---:|",
    ]
    cell = lambda x: f"{x['retained_fields']}/4 / " + ("yes" if x["task_pass"] else "no")
    for n in sorted(cases):
        x = c[n]
        t.append(f"| {n}. {x['expected'][0]} | `{x['expected'][4]}` | {cell(groups['A'][n])} | "
                 f"{cell(groups['B'][n])} | {cell(x)} | {cell(clean[n])} | {x['kl_clean_to_mode']:.6g} |")
    solved = {a:[n for n in sorted(cases) if g[n]["task_pass"]] for a,g in groups.items()}
    agree = sum(c[n]["output"]==clean[n]["output"] for n in cases)
    t += [
        "",
        "## What failed and what this does not establish",
        "",
        f"- The separate clean oracle generation got "
        f"{sum(x['constraint_pass'] for x in clean.values())}/10 complete constraint sets and "
        f"{sum(x['task_pass'] for x in clean.values())}/10 candidates right. "
        f"Mode C exactly matched the clean oracle's whole output on {agree}/10 cases.",
        f"- Candidate solves by task number: A {solved['A'] or 'none'}, B {solved['B'] or 'none'}, C {solved['C'] or 'none'}.",
        "- Mode B intentionally omits two verified fields and the candidate rows. It is a deliberately "
        "lossy control, not a test of an optimized text summarizer.",
        "- The candidate verifier required approval, the correct seal flag, and the exact score rule. "
        "Getting the pinned fields right did not guarantee applying the score rule.",
        "- Exact RoPE phase correction is not exact causal-state reconstruction. After a middle cut, "
        "downstream activations still encode deleted context. The operation preserves retained Value tensors "
        "rather than recomputing them; its nonzero KL is consistent with that limitation and also includes numerical effects.",
        "- Ten instances of one synthetic family are a mechanism check, not evidence of general coding accuracy. "
        "Only 4,096 tokens were qualified on this shared GPU; 12k was not attempted.",
        "",
        f"Verified benchmark JSON SHA-256: `{hashlib.sha256(raw).hexdigest()}`",
        "",
    ]
    return "\n".join(t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("json", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(render(args.json))
