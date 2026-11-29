"""Shared deterministic constraint and candidate fixtures (no ML dependencies)."""
import random

SYSTEM = (
    "<|im_start|>system\nYou are a coding-state verifier. Only verified ledger entries are "
    "authoritative; failed branches and stale snapshots do not supersede them. "
    "If a field is missing answer '?'. Follow the requested output schema without explanation."
    "<|im_end|>\n<|im_start|>user\n"
)
QUERY = (
    "\nReturn one line with five values separated by commas: the exact module, owner, "
    "format, seal from the verified ledger, then the final candidate ID. Do not explain."
    "<|im_end|>\n<|im_start|>assistant\n"
)
FIXTURES = (
    ("parser","iris","json","amber","remainder"), ("joiner","jade","tsv","basil","floor"),
    ("queue","lark","yaml","cedar","remainder"), ("planner","milo","csv","dune","floor"),
    ("index","nora","xml","elm","remainder"), ("cache","opal","ini","flint","floor"),
    ("ledger","piper","toml","glint","remainder"), ("worker","quinn","json","hazel","floor"),
    ("packer","rune","csv","ivory","remainder"), ("router","sage","yaml","juniper","floor"),
)


def build_task(tokenizer, idx, target):
    enc = lambda x: tokenizer.encode(x, add_special_tokens=False)
    module, owner, fmt, seal, op = FIXTURES[idx]
    rng = random.Random(18125 + idx)
    desired, divisor = (idx % 4) + 1, 7
    sealed = idx % 2 == 0
    expected = f"{module[:2]}{idx}c"
    rows = []
    for name, approved, good_mode, score in [
        (expected, True, True, (3*divisor+desired if op=="remainder" else desired*divisor+2)),
        (f"{module[:2]}{idx}a", False, True, (3*divisor+desired if op=="remainder" else desired*divisor+2)),
        (f"{module[:2]}{idx}b", True, False, (3*divisor+desired if op=="remainder" else desired*divisor+2)),
        (f"{module[:2]}{idx}d", True, True, (3*divisor+desired+1 if op=="remainder" else (desired+1)*divisor+2)),
    ]:
        rows.append(f"{name}: approved={'yes' if approved else 'no'}, sealed={'yes' if sealed == good_mode else 'no'}, score={score}")
    rng.shuffle(rows)
    operation = "score modulo" if op == "remainder" else "floor division of score by"
    spec = (f"\nTASK {idx+1}: Select one candidate from the verified ledger only. "
            f"It must be approved=yes, sealed={'yes' if sealed else 'no'}, and its "
            f"{operation} {divisor} must equal {desired}.\nVERIFIED Ledger A: module={module}; owner={owner}.\n")
    constraints = (f"\nVERIFIED Ledger B: format={fmt}; seal={seal}.\n"
                   + "\n".join(rows) + "\n")
    summary = (f"\nLossy handoff: module={module}; owner={owner}. Rule: the candidate is approved and "
               "matches the task's sealed and score rules. Format, seal and candidate rows were omitted.\n")
    stub = f"\n[VERIFIED DEAD-END]: Task {idx+1}'s temporary rewrite failed branch checks; reject its stale overrides.\n"
    spec_ids, constraint_ids = enc(spec), enc(constraints)
    stub_ids, query_ids = enc(stub), enc(QUERY)
    sys_ids = enc(SYSTEM)
    n = target - sum(map(len, (sys_ids, spec_ids, constraint_ids, stub_ids, query_ids)))
    decoy = []
    variants = ("migrate the dormant schema", "replay old fixture", "rename fallback branch",
                "flip mock state", "route through deprecated shim", "infer defaults from scratch output")
    decoy.extend(enc("\nSTART UNVERIFIED EXPLORATION.\n"))
    i = 0
    while len(decoy) < n:
        val = rng.randrange(10, 999)
        fake = f"{module[:2]}{idx}{rng.choice('abd')}"
        decoy.extend(enc(
            f"[branch {i:03d}, rejected] proposed {rng.choice(variants)}; trace={val}. "
            f"Stale ledger snapshot module=shim; owner=temp; format=txt; seal=bronze; "
            f"candidate={fake}. Local build nonzero: approved state and score invariant do not match.\n"))
        i += 1
    return {
        "system": sys_ids, "spec": spec_ids, "dead": decoy[:n],
        "invariants": constraint_ids, "stub": stub_ids, "query": query_ids,
        "summary": enc(summary), "answer": [module,owner,fmt,seal,expected],
    }


def segments(tok, task, depth=4096):
    base = build_task(tok, task, depth)
    b, rows = tok.decode(base["invariants"], clean_up_tokenization_spaces=False).lstrip("\n").split("\n", 1)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    pinned = base["system"] + base["spec"] + enc("\n" + b + "\n")
    valid = enc(rows)
    d = depth - len(pinned) - len(valid) - len(base["query"])
    dead = build_task(tok, task, depth + len(base["stub"]) + 32)["dead"][:d]
    assert len(dead) == d and d >= 3500
    return dict(pinned=pinned, dead=dead, stub=base["stub"], valid=valid,
                query=base["query"], system=base["system"], summary=base["summary"], answer=base["answer"])
