"""Reviewer identity checks; unit tests create no cache weights and call no model service."""
import json
from pathlib import Path

import pytest

pytest.importorskip("mlx.core", exc_type=ImportError)

from experiments.paper3 import bootstrap_dense_cache as b


def test_reviewer_receipt_rejects_mutated_cache_and_missing_parity(tmp_path, monkeypatch):
    cache = tmp_path/"cache.safetensors"
    cfg = tmp_path/"config.json"
    cache.write_bytes(b"synthetic cache blob")
    cfg.write_text('{"model_type":"qwen3"}')
    mon_meta = {"model":"fixed reviewer fixture","revision":"rev","prefix_sha256":b.PREFIX_SHA}
    monkeypatch.setattr(b,"cache_meta",lambda:mon_meta)
    receipt = dict(schema=b.SCHEMA,metadata=mon_meta,prefix_tokens=8176,
                   snapshot_config_sha256=b.sha(cfg),cache_sha256=b.file_sha(cache),
                   cold_warm_bit_identical=True,rollback_bit_identical=True)
    b.sidecar(cache).write_text(json.dumps(receipt))
    assert b.reviewer_receipt(cache,cfg)==receipt
    cache.write_bytes(b"changed synthetic cache")
    with pytest.raises(ValueError,match="provenance"):
        b.reviewer_receipt(cache,cfg)
    receipt["cache_sha256"]=b.file_sha(cache)
    receipt["rollback_bit_identical"]=False
    b.sidecar(cache).write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match="provenance"):
        b.reviewer_receipt(cache,cfg)


def test_scratch_guard_rejects_archive_symlink(tmp_path, monkeypatch):
    archive=tmp_path/"archived"
    archive.mkdir()
    alias=tmp_path/"alias"
    alias.symlink_to(archive,target_is_directory=True)
    monkeypatch.setattr(b,"ROOT",archive)
    assert b.scratch(tmp_path/"reviewer"/"cache.safetensors").name=="cache.safetensors"
    with pytest.raises(ValueError,match="outside"):
        b.scratch(alias/"cache.safetensors")


def test_dense_snapshot_needs_pinned_local_files(tmp_path):
    with pytest.raises(ValueError,match="pinned"):
        b.dense_snapshot(tmp_path)
    snap=tmp_path/b.DENSE_REV
    snap.mkdir()
    with pytest.raises(ValueError,match="missing"):
        b.dense_snapshot(snap)
    (snap/"config.json").write_text("{}")
    (snap/"model.safetensors").touch()
    assert b.dense_snapshot(snap)==snap
