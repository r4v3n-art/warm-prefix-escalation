"""Backend-neutral registry of protected token spans."""
from dataclasses import dataclass, replace

KINDS = frozenset({"system", "spec", "verified_invariant", "exploration", "stub"})


@dataclass(frozen=True)
class Span:
    id: str
    start: int
    end: int
    kind: str
    pinned: bool = False
    label: str = ""


class SpanRegistry:
    def __init__(self):
        self._spans = {}

    @property
    def spans(self):
        return tuple(sorted(self._spans.values(), key=lambda s: (s.start, s.end, s.id)))

    def __getitem__(self, key):
        return self._spans[key]

    def add(self, span):
        if (not span.id or span.id in self._spans or span.kind not in KINDS
                or not 0 <= span.start < span.end):
            raise ValueError(f"invalid or duplicate span: {span.id!r}")
        self._spans[span.id] = span

    def pin(self, span_id, start, end, label):
        if span_id in self._spans:
            s = self[span_id]
            if (s.start, s.end) != (start, end):
                raise ValueError("existing span bounds do not match")
            self._spans[span_id] = replace(s, pinned=True, label=label)
        else:
            self.add(Span(span_id, start, end, "verified_invariant", True, label))

    def plan_excision(self, start, end):
        if start >= end:
            raise ValueError("excision must be nonempty")
        if any(s.pinned and s.start < end and start < s.end for s in self.spans):
            raise ValueError("excision overlaps a pinned span")
        delta = end - start
        new = {}
        reserved = set(self._spans)
        for s in self.spans:
            if s.end <= start:
                new[s.id] = s
            elif s.start >= end:
                new[s.id] = replace(s, start=s.start-delta, end=s.end-delta)
            else:
                if s.start < start:
                    new[s.id] = replace(s, end=start)
                if end < s.end:
                    key = s.id
                    if key in new:
                        index = 1
                        while f"{s.id}:split{index}" in reserved:
                            index += 1
                        key = f"{s.id}:split{index}"
                        reserved.add(key)
                    new[key] = replace(s, id=key, start=start, end=s.end-delta)
        return new
