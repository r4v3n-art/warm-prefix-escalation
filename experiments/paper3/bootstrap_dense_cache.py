"""Build and verify a reviewer-owned E2 dense prefix cache using only pinned 32B MLX assets."""
import argparse
import fcntl
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from benchmarks.coding_tasks_p3 import TASKS
from benchmarks.mlx_scale_pilot import id_hash
from experiments.paper3.exp_b_escalation_mlx import INSTRUCTION, encode, frames, repository_notes, spec, state_for
from experiments.paper3.exp_b_v2_handoff_mlx import ROOT, sha
from experiments.paper3.exp_d_dense32b_mlx import DENSE_MODEL, DENSE_REV, snapshot

PREFIX_SHA = "bcb4dc01d39375bd3ddce8bf227462b9742f921ca6e60def6a68aa57507e0b16"
SCHEMA = "paper3-e2-reviewer-cache-v1"


def scratch(path):
    path = path.expanduser().resolve()
    if path.is_relative_to(ROOT.resolve()):
        raise ValueError("reviewer artifacts must be outside the archived results directory")
    return path


def dense_snapshot(path=None):
    path = (path or snapshot(DENSE_MODEL, DENSE_REV)).expanduser().absolute()
    if path.name != DENSE_REV or not path.is_dir():
        raise ValueError(f"provide the local pinned {DENSE_MODEL} snapshot directory named {DENSE_REV}")
    if not (path/"config.json").is_file() or not list(path.glob("*.safetensors")):
        raise ValueError("local dense snapshot files are missing")
    return path


def prefix_for(tok):
    notes = tok.decode(encode(tok, repository_notes())[:8168])
    prefix, tail = frames(tok, notes)
    if len(prefix) != 8176 or id_hash(prefix) != PREFIX_SHA:
        raise ValueError("dense tokenizer does not reproduce the pinned E2 prefix")
    return prefix, tail


def cache_meta():
    return dict(model=DENSE_MODEL, revision=DENSE_REV, prefix_sha256=PREFIX_SHA,
                mlx=version("mlx"), mlx_lm=version("mlx-lm"))


def sidecar(path):
    return path.with_suffix(".provenance.json")


def file_sha(path):
    # Dense KV files are large; never load the entire artifact into Python RAM.
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def reviewer_receipt(path, config):
    path = scratch(path)
    proof = json.loads(sidecar(path).read_text())
    if (proof.get("schema") != SCHEMA or proof.get("metadata") != cache_meta()
            or proof.get("snapshot_config_sha256") != sha(config)
            or proof.get("cache_sha256") != file_sha(path)
            or proof.get("prefix_tokens") != 8176
            or proof.get("cold_warm_bit_identical") is not True
            or proof.get("rollback_bit_identical") is not True):
        raise ValueError("reviewer cache provenance or identity mismatch")
    return proof


def bootstrap(output, model_path):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import save_prompt_cache
    import numpy as np

    output = scratch(output)
    if output.suffix != ".safetensors":
        raise ValueError("cache output must end in .safetensors")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".bootstrap.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() or sidecar(output).exists():
            raise FileExistsError("reviewer cache/provenance output already exists")
        dense_path = dense_snapshot(model_path)
        model, tok = load(dense_path)
        if model.model_type != "qwen3" or len(model.model.layers) != 64:
            raise ValueError("expected the pinned dense Qwen3-32B architecture")
        prefix, tail = prefix_for(tok)
        task = TASKS[0]
        tokens = encode(tok, spec(task)+INSTRUCTION)
        meta = cache_meta()

        def probe(state):
            state.prefill_span("task", tokens, "spec")
            return np.asarray(state.prefill_span("answer", tail)).copy()

        with TemporaryDirectory(prefix=".paper3-cache-", dir=output.parent) as tmp:
            pending = Path(tmp)/output.name
            cold, cold_ms = state_for(model, prefix)
            save_prompt_cache(str(pending), cold.cache, meta)
            expected = probe(cold)
            del cold
            gc.collect()
            mx.clear_cache()
            warm, warm_ms = state_for(model, prefix, pending, meta)
            actual = probe(warm)
            if expected.tobytes() != actual.tobytes():
                raise ValueError("cold/warm next-token logits differ")
            warm._forward([mx.argmax(warm.logits).item()])
            warm.rollback_to(len(prefix))
            if warm.checkpoint() != len(prefix) or warm.ids != prefix:
                raise ValueError("rollback did not restore the pinned prefix")
            replay = probe(warm)
            if actual.tobytes() != replay.tobytes():
                raise ValueError("warm/rollback next-token logits differ")
            proof = dict(schema=SCHEMA, metadata=meta, snapshot_config_sha256=sha(dense_path/"config.json"),
                         cache_sha256=file_sha(pending), prefix_tokens=len(prefix), probe_task=task.name,
                         cold_warm_bit_identical=True, rollback_bit_identical=True,
                         logits_sha256=sha256(expected.tobytes()).hexdigest(),
                         cold_prefix_ms=cold_ms, warm_load_ms=warm_ms, created_unix=time())
            manifest = Path(tmp)/sidecar(output).name
            manifest.write_text(json.dumps(proof,indent=2)+"\n")
            # link creates each destination without ever clobbering an existing artifact.
            output.hardlink_to(pending)
            try:
                sidecar(output).hardlink_to(manifest)
            except BaseException:
                output.unlink()
                raise
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dense-snapshot", type=Path)
    args = p.parse_args()
    print(json.dumps(bootstrap(args.output, args.dense_snapshot), indent=2))


if __name__ == "__main__":
    main()
