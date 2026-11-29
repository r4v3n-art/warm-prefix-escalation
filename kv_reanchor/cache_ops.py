"""Exact relative RoPE transform for a dense, unquantized HF DynamicCache."""
import inspect

import torch


def get_kv(cache, layer_idx):
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def set_kv(cache, layer_idx, k, v):
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        layer.keys, layer.values = k, v
    else:
        cache.key_cache[layer_idx], cache.value_cache[layer_idx] = k, v


def _layers(cache):
    if hasattr(cache, "layers"):
        return len(cache.layers)
    return len(cache.key_cache)


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


@torch.inference_mode()
def delta_coefficients(rotary, reference, delta):
    """Get the relative phase from the actual module, canceling attention scaling."""
    if delta < 0:
        raise ValueError("delta must be nonnegative")
    kind = getattr(rotary, "rope_type", "default")
    if kind.startswith("dynamic") or kind == "longrope":
        raise ValueError("position-dependent RoPE frequencies are not supported")
    pos = torch.tensor([[0, delta]], device=reference.device)
    probe = torch.empty(0, device=reference.device, dtype=torch.float32)
    cos, sin = rotary(probe, pos)
    scale = cos[0, 0]
    c, s = cos[0, 1] / scale, sin[0, 1] / scale
    if c.numel() > reference.shape[-1] or c.numel() % 2 or not torch.isfinite(c).all():
        raise ValueError("invalid rotary dimensions or scale")
    return c, s


def _shift_rotary(keys, c, s):
    width = c.numel()
    x = keys[..., :width].float()
    return x * c - rotate_half(x) * s


@torch.inference_mode()
def shift_keys(keys, rotary, delta):
    c, s = delta_coefficients(rotary, keys, delta)
    out = torch.empty_like(keys)
    out[..., :c.numel()].copy_(_shift_rotary(keys, c, s))
    out[..., c.numel():].copy_(keys[..., c.numel():])
    return out


def _layout(cache, start, end):
    n = cache.get_seq_length()
    if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= n):
        raise ValueError(f"invalid [{start}, {end}) for cache length {n}")
    layers = []
    for i in range(_layers(cache)):
        if hasattr(cache, "layers") and (
            type(cache.layers[i]).__name__ != "DynamicLayer"
            or getattr(cache, "offloading", False)
        ):
            raise ValueError("only dense, non-offloaded DynamicCache layers are supported")
        k, v = get_kv(cache, i)
        if k is None or v is None or k.ndim != 4 or v.ndim != 4:
            raise ValueError("expected initialized rank-four keys and values")
        if k.shape[-2] != n or v.shape[-2] != n or not k.is_floating_point():
            raise ValueError("cache has inconsistent lengths or unsupported keys")
        layers.append((k, v))
    return n, layers


@torch.inference_mode()
def excise_range(cache, rotary, start, end):
    """Mutate the same cache object. Stage replacements so failure does not half-splice it."""
    n, layers = _layout(cache, start, end)
    d = end - start
    staged, coeff = [], {}
    for k, v in layers:
        if end == n:
            # A contiguous copy, even when the slice is contiguous, frees the old storage.
            new_k, new_v = k[..., :start, :].clone(), v[..., :start, :].clone()
        else:
            if k.device not in coeff:
                coeff[k.device] = delta_coefficients(rotary, k, d)
            c, s = coeff[k.device]
            width = c.numel()
            new_k = k.new_empty((*k.shape[:-2], n - d, k.shape[-1]))
            new_k[..., :start, :].copy_(k[..., :start, :])
            # Bound FP32 intermediates for long spans.
            for i in range(end, n, 256):
                j = min(n, i + 256)
                src = k[..., i:j, :]
                dst = new_k[..., i - d:j - d, :]
                dst[..., :width].copy_(_shift_rotary(src, c, s))
                dst[..., width:].copy_(src[..., width:])
            new_v = torch.cat((v[..., :start, :], v[..., end:, :]), dim=-2)
        staged.append((new_k, new_v))
    for i, (k, v) in enumerate(staged):
        set_kv(cache, i, k, v)
    if hasattr(cache, "_seen_tokens"):  # legacy DynamicCache counter
        cache._seen_tokens = n - d


@torch.inference_mode()
def append_tokens(model, cache, ids):
    """Incremental prefill; materialize logits only for the last appended token."""
    device = model.get_input_embeddings().weight.device
    t = torch.as_tensor(ids, dtype=torch.long, device=device)
    if t.ndim != 1 or not t.numel():
        raise ValueError("append_tokens requires a nonempty, single sequence")
    start = cache.get_seq_length()
    body = model.model
    legacy = "cache_position" in inspect.signature(body.forward).parameters
    # Bound explicit rectangular SDPA masks to 512 query rows.
    for offset in range(0, t.numel(), 512):
        chunk = t[offset:offset + 512]
        positions = torch.arange(start + offset, start + offset + chunk.numel(), device=device)
        kwargs = dict(input_ids=chunk.unsqueeze(0), past_key_values=cache,
                      use_cache=True, position_ids=positions.unsqueeze(0))
        if legacy:
            kwargs["cache_position"] = positions
        out = body(**kwargs)
        if out.past_key_values is not cache or cache.get_seq_length() != start + offset + chunk.numel():
            raise RuntimeError("model did not append to the supplied DynamicCache")
    return model.lm_head(out.last_hidden_state[:, -1, :])[0].float()


@torch.inference_mode()
def read_tail_logits(model, cache, token):
    """One-token readout using prefix views, without mutating any stored layer."""
    from copy import copy

    n = cache.get_seq_length()
    if n < 1:
        raise ValueError("empty cache has no boundary logits")
    view = copy(cache)
    if hasattr(cache, "layers"):
        view.layers = [copy(layer) for layer in cache.layers]
    else:
        view.key_cache, view.value_cache = list(cache.key_cache), list(cache.value_cache)
    for i in range(_layers(cache)):
        k, v = get_kv(cache, i)
        set_kv(view, i, k[..., :-1, :], v[..., :-1, :])
    if hasattr(view, "_seen_tokens"):
        view._seen_tokens = n - 1
    return append_tokens(model, view, [token])
