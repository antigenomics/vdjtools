"""Edit-distance repertoire overlap using batched seqtree junction matching."""
from __future__ import annotations

from vdjtools.cores import kernel_threads

import numpy as np
import polars as pl

from ..io.schema import JUNCTION_AA
from .metrics import _aggregate
from ._junctions import junction_pairs


def fuzzy_overlap(a: pl.DataFrame, b: pl.DataFrame, scope: str = "1,0,0,1",
                  threads: int = 0) -> pl.DataFrame:
    """Fuzzy-matched clonotype pairs between two samples (within an edit scope).

    Both samples are collapsed to unique ``junction_aa`` values (counts summed,
    frequencies recomputed within each sample); the two CDR3 lists are handed to
    :func:`junction_pairs`, and the returned within-scope pairs are joined
    back to per-clonotype counts and frequencies.

    Args:
        a: First clonotype frame (canonical schema).
        b: Second clonotype frame.
        scope: edit-distance scope ``"subs,ins,dels,total"`` (default one
            substitution).
        threads: Worker threads for the native search (``0`` = all cores).

    Returns:
        A ``pl.DataFrame``, one row per matched pair, with columns ``a_cdr3, b_cdr3,
        n_subs, score, count_a, freq_a, count_b, freq_b``. Empty (with that schema)
        when nothing matches.

    """
    a_agg = _aggregate(a, [JUNCTION_AA], index=True)
    b_agg = _aggregate(b, [JUNCTION_AA], index=True)
    pairs = junction_pairs(a_agg[JUNCTION_AA].to_list(), b_agg[JUNCTION_AA].to_list(),
                            scope=scope, threads=kernel_threads(threads))

    out_schema = ["a_cdr3", "b_cdr3", "n_subs", "score",
                  "count_a", "freq_a", "count_b", "freq_b"]
    if pairs.height == 0:
        return pl.DataFrame(schema={
            "a_cdr3": pl.Utf8, "b_cdr3": pl.Utf8, "n_subs": pl.Int64, "score": pl.Int64,
            "count_a": pl.Int64, "freq_a": pl.Float64,
            "count_b": pl.Int64, "freq_b": pl.Float64,
        })

    a_join = a_agg.rename({"_idx": "a_idx", "_count": "count_a", "_freq": "freq_a"}).drop(JUNCTION_AA)
    b_join = b_agg.rename({"_idx": "b_idx", "_count": "count_b", "_freq": "freq_b"}).drop(JUNCTION_AA)
    return (pairs.join(a_join, on="a_idx", how="left")
                 .join(b_join, on="b_idx", how="left")
                 .select(out_schema))


def fuzzy_overlap_metrics(a: pl.DataFrame, b: pl.DataFrame, scope: str = "1,0,0,1",
                          threads: int = 0) -> dict:
    """Summary fuzzy-overlap metrics for two samples.

    Computes :func:`fuzzy_overlap` once and derives:

    - **pairs** — number of within-scope matched clonotype pairs.
    - **frac_a_matched** / **frac_b_matched** — fraction of each sample's unique
      clonotypes with at least one fuzzy match in the other.
    - **fuzzy_F** — the frequency-weighted fuzzy analogue of the exact ``F`` metric,
      ``sqrt(Σ_{a matched} freq_a · Σ_{b matched} freq_b)``, where a clonotype's
      frequency is counted once if it has any fuzzy neighbour in the other sample
      (so a clonotype matching several near-variants is not double-weighted).

    Args:
        a: First clonotype frame.
        b: Second clonotype frame.
        scope: edit-distance scope (see :func:`fuzzy_overlap`).
        threads: Worker threads for the native search.

    Returns:
        Dict with keys ``pairs, frac_a_matched, frac_b_matched, fuzzy_F``.

    """
    n_a = a.select(pl.col(JUNCTION_AA).n_unique()).item()
    n_b = b.select(pl.col(JUNCTION_AA).n_unique()).item()
    pairs = fuzzy_overlap(a, b, scope=scope, threads=kernel_threads(threads))

    if pairs.height == 0:
        return {"pairs": 0, "frac_a_matched": 0.0, "frac_b_matched": 0.0, "fuzzy_F": 0.0}

    # Unique matched clonotypes on each side, and their once-counted frequency mass.
    a_matched = pairs.unique(subset="a_cdr3")
    b_matched = pairs.unique(subset="b_cdr3")
    mass_a = float(a_matched["freq_a"].sum())
    mass_b = float(b_matched["freq_b"].sum())
    return {
        "pairs": pairs.height,
        "frac_a_matched": a_matched.height / n_a if n_a else 0.0,
        "frac_b_matched": b_matched.height / n_b if n_b else 0.0,
        "fuzzy_F": float(np.sqrt(mass_a * mass_b)),
    }
