"""Verifier-pinned inference state for PyTorch and MLX."""
from .spans import Span, SpanRegistry

__all__ = ["Span", "SpanRegistry", "VerifierKVState"]


def __getattr__(name):
    if name == "VerifierKVState":
        from .state import VerifierKVState
        return VerifierKVState
    raise AttributeError(name)
