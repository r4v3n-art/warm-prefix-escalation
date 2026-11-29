import pytest
torch = pytest.importorskip("torch", reason="optional PyTorch RoPE backend")
pytest.importorskip("transformers", reason="optional PyTorch RoPE backend")
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from kv_reanchor import VerifierKVState
from kv_reanchor.cache_ops import get_kv, rotate_half, shift_keys


def config():
    return Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=96,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=2,
        rope_theta=5_000_000.0,
        rope_parameters={"rope_type":"default","rope_theta":5_000_000.0},
        attn_implementation="sdpa")


@pytest.fixture
def model():
    torch.manual_seed(17)
    return Qwen3ForCausalLM(config()).eval()


@pytest.mark.parametrize("dtype,threshold", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("scale,rotary_width", [(1.0,16),(1.2,8)])
def test_exact_rope_math(dtype, threshold, scale, rotary_width):
    rotary = Qwen3RotaryEmbedding(config())
    rotary.attention_scaling = scale
    rotary.inv_freq = rotary.inv_freq[:rotary_width//2]
    gen = torch.Generator().manual_seed(123)
    raw = (1.6 * torch.rand(1, 2, 24, 16, generator=gen) - .8).to(dtype)
    pos = torch.arange(7012, 7036).unsqueeze(0)
    d = 2821
    def apply(p):
        c,s = rotary(raw,p)
        h = raw[..., :rotary_width].float()
        rh = h*c.unsqueeze(1).float() + rotate_half(h)*s.unsqueeze(1).float()
        return torch.cat((rh.to(dtype),raw[..., rotary_width:]), dim=-1)
    got = shift_keys(apply(pos), rotary, d)
    err = (got.float() - apply(pos-d).float()).abs().max().item()
    print(f"{dtype=} {scale=} {rotary_width=} max_abs_error={err:.9g}")
    assert err < threshold
    assert torch.equal(got[...,rotary_width:], raw[...,rotary_width:])


def test_pin_protection_span_shifting_and_values(model):
    s = VerifierKVState(model)
    s.prefill_span("spec", [1,2,3], "spec")
    s.pin("spec",0,3,"immutable")
    s.prefill_span("dead", [4,5,6,7])
    s.prefill_span("fact", [8,9], "verified_invariant", pinned=True)
    s.prefill_span("tail", [10,11])
    before = [(k.clone(),v.clone()) for k,v in [get_kv(s.cache,i) for i in range(2)]]
    with pytest.raises(ValueError,match="pinned"): s.excise_range(2,5)
    with pytest.raises(ValueError,match="pinned"): s.excise("fact")
    assert s.cache.get_seq_length() == 11
    lim = id(s.cache)
    s.excise("dead")
    assert id(s.cache) == lim and s.cache.get_seq_length() == 7
    assert (s.registry["fact"].start,s.registry["fact"].end) == (3,5)
    assert (s.registry["tail"].start,s.registry["tail"].end) == (5,7)
    assert s.registry["fact"].pinned
    for i,(k,v) in enumerate(before):
        nk,nv = get_kv(s.cache,i)
        assert torch.equal(nk[..., :3,:],k[..., :3,:])
        assert torch.equal(nv,torch.cat((v[..., :3,:],v[..., 7:,:]),dim=-2))
    assert s.logits.shape == (128,)  # lazy readout does not mutate the cache
    assert s.cache.get_seq_length() == 7
    s.excise_and_stub(5,6,[20,21])
    assert s.cache.get_seq_length() == 8
    assert s.ids == [1,2,3,8,9,11,20,21]


def test_trailing_excision_bit_identical(model):
    clean = VerifierKVState(model)
    s = VerifierKVState(model)
    prefix = [12,30,20,10,46,51,55,98]
    expect = clean.prefill_span("prefix",prefix)
    s.prefill_span("prefix",prefix)
    s.prefill_span("discard",[7,18,30,20,14])
    s.excise("discard")
    assert torch.equal(s.logits,expect)
    for i in range(2):
        assert all(torch.equal(a,b) for a,b in zip(get_kv(s.cache,i),get_kv(clean.cache,i)))
    assert torch.equal(s.prefill_span("next",[20]),clean.prefill_span("next",[20]))


def test_middle_excision_does_not_recompute_values_or_equal_clean(model):
    s = VerifierKVState(model)
    clean = VerifierKVState(model)
    for state in [s, clean]:
        state.prefill_span("prefix",[4,5,6])
        if state is s:
            s.prefill_span("dead",[7,8,9,10])
        state.prefill_span("suffix",[11,12,13])
    s.excise("dead")
    assert s.ids == clean.ids
    assert not torch.equal(get_kv(s.cache,1)[1],get_kv(clean.cache,1)[1])
    assert not torch.equal(s.prefill_span("read",[20]),clean.prefill_span("read",[20]))


def test_partial_excision_splits_span_and_clears_cache(model):
    s = VerifierKVState(model)
    s.prefill_span("work", [1,2,3,4,5,6])
    s.excise_range(2,4)
    assert [(x.id,x.start,x.end) for x in s.registry.spans] == [
        ("work",0,2),("work:split1",2,4)]
    s.excise_range(0,4)
    assert s.cache.get_seq_length() == 0
    assert not s.registry.spans
    assert s.prefill_span("new", [1]).shape == (128,)


def test_legacy_list_adapter_and_seen_token_counter(model):
    from kv_reanchor.cache_ops import excise_range, set_kv

    class LegacyCache:
        def __init__(self):
            self.key_cache = [torch.ones(1,2,6,16)]
            self.value_cache = [torch.arange(192).reshape(1,2,6,16).float()]
            self._seen_tokens = 6
        def get_seq_length(self):
            return self.key_cache[0].shape[-2]

    c = LegacyCache()
    k, v = get_kv(c, 0)
    set_kv(c, 0, k, v)
    excise_range(c, model.model.rotary_emb, 1, 3)
    assert c.get_seq_length() == c._seen_tokens == 4
    assert torch.equal(get_kv(c,0)[1],v[..., [0,3,4,5],:])


def test_online_checkpoint_rollback(model, monkeypatch):
    import kv_reanchor.state as state
    import kv_reanchor.cache_ops as ops

    clean = VerifierKVState(model)
    s = VerifierKVState(model)
    for x in (s, clean):
        x.prefill_span("spec", [11, 21, 31, 41], "spec", pinned=True)
    pos = s.checkpoint()
    s.prefill_span("dead", [51, 61, 71])
    s.pin("protected", 5, 6)
    with monkeypatch.context() as m:
        def unexpected(*args, **kwargs):
            pytest.fail("rollback must not rotate or re-prefill")
        m.setattr(state, "append_tokens", unexpected)
        m.setattr(ops, "delta_coefficients", unexpected)
        with pytest.raises(ValueError, match="pinned"):
            s.rollback_to(pos)
        assert s.checkpoint() == 7 and s.ids == [11, 21, 31, 41, 51, 61, 71]
        s.rollback_to(6)
        assert (s.registry["dead"].start, s.registry["dead"].end) == (4, 6)
        assert s.registry["protected"].pinned
        s.rollback_to(6)  # no-op
        for bad in [-1, 7, 5.5, True]:
            with pytest.raises(ValueError, match="outside"):
                s.rollback_to(bad)

    s = VerifierKVState(model)
    boundary = s.prefill_span("spec", [11, 21, 31, 41], "spec", pinned=True)
    pos = s.checkpoint()
    s.prefill_span("dead", [51, 61, 71])
    with monkeypatch.context() as m:
        m.setattr(state, "append_tokens", unexpected)
        m.setattr(ops, "delta_coefficients", unexpected)
        s.rollback_to(pos)
    assert s.checkpoint() == pos and s.ids == clean.ids
    assert [span.id for span in s.registry.spans] == ["spec"]
    assert torch.equal(s.logits, boundary)
    for i in range(2):
        assert all(torch.equal(a,b) for a,b in zip(get_kv(s.cache,i), get_kv(clean.cache,i)))
    for label, ids in [("stub", [17,18]), ("valid", [19,22,23]), ("query", [9])]:
        assert torch.equal(s.prefill_span(label, ids), clean.prefill_span(label, ids))
