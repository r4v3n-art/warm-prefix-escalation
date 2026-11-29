import pytest

mx = pytest.importorskip("mlx.core")
from mlx_lm.models.qwen3_moe import Model, ModelArgs

from kv_reanchor.mlx_backend import MLXVerifierKVState


def test_trim_protects_pins_and_matches_clean_moe():
    mx.random.seed(18125)
    model = Model(ModelArgs(
        model_type="qwen3_moe", hidden_size=32, num_hidden_layers=2,
        intermediate_size=48, num_attention_heads=4, num_experts=4,
        num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
        moe_intermediate_size=24, rms_norm_eps=1e-6, vocab_size=128,
        num_key_value_heads=2, head_dim=8, rope_theta=10000.0,
        tie_word_embeddings=False, max_position_embeddings=2048, norm_topk_prob=True,
    ))
    model.eval()
    mx.eval(model.parameters())
    clean, dirty = [MLXVerifierKVState(model, chunk_tokens=32) for _ in range(2)]
    prefix = [1, 2, 3, 4] * 10
    for s in (clean, dirty):
        s.prefill_span("spec", prefix, "spec", pinned=True)
    pos = dirty.checkpoint()
    assert pos == len(prefix)
    dirty.prefill_span("rejected", [21, 36, 15, 30] * 70)
    with pytest.raises(ValueError, match="pinned"):
        dirty.rollback_to(pos - 1)
    assert dirty.checkpoint() == pos + 280
    with pytest.raises(ValueError, match="outside"):
        dirty.rollback_to(pos + 281)
    dirty.rollback_to(pos)
    assert dirty.checkpoint() == pos and dirty.ids == prefix
    assert [s.id for s in dirty.registry.spans] == ["spec"]
    assert mx.array_equal(clean.logits, dirty.logits).item()
    for name, ids in [("stub", [41, 42, 43]), ("valid", [17, 27, 37] * 11), ("query", [6, 7, 8, 9])]:
        expected = clean.prefill_span(name, ids)
        got = dirty.prefill_span(name, ids)
        assert mx.array_equal(got, expected).item()
    assert clean.generate(8, set()) == dirty.generate(8, set())
