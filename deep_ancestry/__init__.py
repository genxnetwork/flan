"""Compatibility for public names used by older deep_ancestry configurations."""
import flan as _flan

__all__ = _flan.__all__


def __getattr__(name):
    return getattr(_flan, name)
