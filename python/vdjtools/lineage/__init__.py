"""B-cell lineage, somatic hypermutation and selection.

Eager within the subpackage, lazy outside it: ``import vdjtools`` still pulls nothing from here,
and importing ``vdjtools.lineage`` costs polars and numpy only. This mirrors
:mod:`vdjtools.model`; a module-level ``__getattr__`` was tried and removed, because a submodule
named ``profile`` beside a function named ``profile`` makes ``from . import profile`` recurse
through the package's own attribute hook. The module is :mod:`~vdjtools.lineage.mutations`,
named for what it emits, and the collision cannot recur.

The entry points land in dependency order -- mutation profiles first, because they need no
clonal family, no tree and no external backend, and two of the three analyses this subsystem
exists for never build a tree at all.
"""
from __future__ import annotations

from .mutations import (IMGT_V_LENGTH, IMGT_V_REGIONS, profile, profile_summary, region_map)
from .schema import MASK_REASONS, STATUSES, manifest

__all__ = ["profile", "profile_summary", "region_map", "IMGT_V_REGIONS", "IMGT_V_LENGTH",
           "STATUSES", "MASK_REASONS", "manifest"]
