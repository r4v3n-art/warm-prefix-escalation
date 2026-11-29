"""Sequence spans, pinning, surgery, and greedy generation."""
import torch
from transformers import DynamicCache

from .cache_ops import append_tokens, excise_range, read_tail_logits

from .spans import KINDS, Span, SpanRegistry


class VerifierKVState:
    """Single unbatched sequence; KV activations do not undo historical attention."""

    def __init__(self, model, tokenizer=None):
        self.model, self.tokenizer = model, tokenizer
        self.rotary = model.model.rotary_emb
        self.cache = DynamicCache()
        self.registry = SpanRegistry()
        self.ids = []
        self._checkpoints = {}
        self._logits = None
        self._serial = 0

    def _id(self, kind):
        while True:
            self._serial += 1
            key = f"{kind}-{self._serial}"
            if key not in self.registry._spans:
                return key

    def _encode(self, data):
        if isinstance(data, str):
            if self.tokenizer is None:
                raise ValueError("text needs a tokenizer")
            return self.tokenizer.encode(data, add_special_tokens=False)
        return list(data)

    @property
    def logits(self):
        if self._logits is None:
            if not self.ids:
                raise ValueError("empty cache has no boundary logits")
            self._logits = read_tail_logits(self.model, self.cache, self.ids[-1])
        return self._logits

    def prefill_span(self, span_id, data, kind="exploration", pinned=False, label=""):
        ids = self._encode(data)
        start = len(self.ids)
        if not ids or not span_id or span_id in self.registry._spans or kind not in KINDS:
            raise ValueError("prefill span must be nonempty, new and have a valid kind")
        logits = append_tokens(self.model, self.cache, ids)
        self.ids.extend(ids)
        self.registry.add(Span(span_id, start, len(self.ids), kind, pinned, label))
        self._logits = logits
        self._checkpoints[len(self.ids)] = logits
        return logits

    def pin(self, span_id, start, end, label=""):
        if not 0 <= start < end <= len(self.ids):
            raise ValueError("pin outside current cache")
        self.registry.pin(span_id, start, end, label)

    def checkpoint(self):
        """Return the current sequence position on this branch.

        This is a position, not a snapshot: it cannot restore a replaced branch.
        At a recorded prefill boundary, rollback also restores saved logits.
        """
        pos = self.cache.get_seq_length()
        if pos != len(self.ids):
            raise RuntimeError("cache length and token IDs disagree")
        return pos

    def rollback_to(self, pos):
        """Drop only trailing tokens, without rotating or re-prefilling the prefix."""
        stop = self.checkpoint()
        if isinstance(pos, bool) or not isinstance(pos, int) or not 0 <= pos <= stop:
            raise ValueError("rollback position outside current cache")
        if pos < stop:
            self.excise_range(pos, stop)

    def excise(self, span_id):
        s = self.registry[span_id]
        self.excise_range(s.start, s.end)

    def excise_range(self, start, end):
        old_n = len(self.ids)
        if not (0 <= start < end <= old_n):
            raise ValueError("excision outside current cache")
        planned = self.registry.plan_excision(start, end)
        excise_range(self.cache, self.rotary, start, end)
        self.registry._spans = planned
        del self.ids[start:end]
        self._checkpoints = {n:v for n,v in self._checkpoints.items() if n <= start}
        self._logits = self._checkpoints.get(start) if end == old_n else None

    def excise_and_stub(self, start, end, stub_text):
        ids = self._encode(stub_text)
        if not ids:
            raise ValueError("stub cannot be empty")
        self.excise_range(start, end)
        return self.prefill_span(self._id("stub"), ids, kind="stub")

    def generate(self, max_new_tokens=32, stop_token_ids=()):
        generated = []
        stops = set(stop_token_ids)
        for _ in range(max_new_tokens):
            token = int(self.logits.argmax().item())
            if token in stops:
                break
            self.prefill_span(self._id("generated"), [token])
            generated.append(token)
        return generated
