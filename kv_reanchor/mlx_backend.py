"""Online trailing rollback for the single-sequence MLX-LM dense KV cache."""
import mlx.core as mx
from mlx_lm.models.cache import KVCache, can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

from .spans import KINDS, Span, SpanRegistry


class MLXVerifierKVState:
    def __init__(self, model, tokenizer=None, chunk_tokens=512):
        if not isinstance(chunk_tokens, int) or chunk_tokens < 1:
            raise ValueError("chunk_tokens must be a positive integer")
        self.model = model
        self.tokenizer = tokenizer
        self.chunk_tokens = chunk_tokens
        self.cache = make_prompt_cache(model)
        if not self.cache or not can_trim_prompt_cache(self.cache) or any(
            type(c) is not KVCache for c in self.cache
        ):
            raise ValueError("expected only trimmable dense MLX-LM KVCache layers")
        self.registry = SpanRegistry()
        self.ids = []
        self._logits = {}
        self._latest = None

    def checkpoint(self):
        pos = self.cache[0].offset
        if pos != len(self.ids) or any(c.offset != pos for c in self.cache):
            raise RuntimeError("cache layer offsets and logical token count disagree")
        return pos

    def pin(self, span_id, start, end, label=""):
        if not 0 <= start < end <= self.checkpoint():
            raise ValueError("pin outside current cache")
        self.registry.pin(span_id, start, end, label)

    @property
    def logits(self):
        if self._latest is None:
            raise ValueError("no saved logits at this position; append tokens first")
        return self._latest

    def rollback_to(self, pos):
        stop = self.checkpoint()
        if type(pos) is not int or not 0 <= pos <= stop:
            raise ValueError("rollback position outside current cache")
        if pos == stop:
            return
        planned = self.registry.plan_excision(pos, stop)
        trimmed = trim_prompt_cache(self.cache, stop - pos)
        if trimmed != stop - pos or any(c.offset != pos for c in self.cache):
            raise RuntimeError("MLX-LM did not trim exactly the requested token count")
        self.registry._spans = planned
        del self.ids[pos:]
        self._logits = {n: v for n, v in self._logits.items() if n <= pos}
        self._latest = self._logits.get(pos)

    def _forward(self, tokens):
        # MLX is lazy: dropping intermediate logits avoids evaluating their LM heads.
        # Select the final position before the Qwen3-MoE LM head to avoid vocab x chunk
        # allocations even when the last chunk is materialized.
        qwen = getattr(self.model, "model_type", None) == "qwen3_moe"
        last = None
        for i in range(0, len(tokens), self.chunk_tokens):
            chunk = mx.array(tokens[i:i+self.chunk_tokens], dtype=mx.int32)[None, :]
            end = i + self.chunk_tokens >= len(tokens)
            if qwen:
                hidden = self.model.model(chunk, cache=self.cache)
                if end:
                    tail = hidden[:, -1:, :]
                    head = self.model.model.embed_tokens.as_linear if self.model.args.tie_word_embeddings else self.model.lm_head
                    last = head(tail)[0, -1].astype(mx.float32)
            else:
                output = self.model(chunk, cache=self.cache)
                if end:
                    last = output[0, -1].astype(mx.float32)
            mx.eval([c.state for c in self.cache], *([last] if end else []))
        self.ids.extend(tokens)
        self._latest = last
        self.checkpoint()
        return last

    def prefill_span(self, span_id, tokens, kind="exploration", pinned=False, label=""):
        if isinstance(tokens, str):
            if self.tokenizer is None:
                raise ValueError("text needs a tokenizer")
            tokens = self.tokenizer.encode(tokens, add_special_tokens=False)
        tokens = list(tokens)
        start = self.checkpoint()
        if not tokens or not span_id or span_id in self.registry._spans or kind not in KINDS:
            raise ValueError("prefill span must be nonempty, new and have a valid kind")
        out = self._forward(tokens)
        self.registry.add(Span(span_id, start, self.checkpoint(), kind, pinned, label))
        self._logits[self.checkpoint()] = out
        return out

    def generate(self, max_new_tokens, stop_token_ids):
        """Return complete greedy output IDs and the stop token (if any)."""
        stops = set(stop_token_ids)
        generated = []
        for _ in range(max_new_tokens):
            token = mx.argmax(self.logits).item()
            if token in stops:
                return generated, token
            generated.append(token)
            self._forward([token])
        return generated, None
