"""B-cell lineage, somatic hypermutation and selection.

Lazy, like every other subpackage: ``import vdjtools.lineage`` pulls polars and numpy and
nothing else until a function that needs more is called.

The entry points land in dependency order -- profiles first, because they need no clonal family,
no tree and no external backend, and two of the three analyses this subsystem exists for never
build a tree at all.
"""
from __future__ import annotations

__all__ = ["profile", "profile_summary", "region_map", "IMGT_V_REGIONS",
           "STATUSES", "MASK_REASONS", "manifest"]


def __getattr__(name: str):
    if name in ("profile", "profile_summary", "region_map", "IMGT_V_REGIONS"):
        from . import profile as _m
        return getattr(_m, name)
    if name in ("STATUSES", "MASK_REASONS", "manifest"):
        from . import schema as _m
        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
