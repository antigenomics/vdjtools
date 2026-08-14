"""Paratope motif grouping — collapse edit-scope-neighbour clonotypes into one feature.

Emerson-style incidence association tests each *exact* public TCRβ. A **paratope motif**
instead groups clonotypes whose CDR3s are within an edit scope (default one substitution)
— optionally requiring the same V and/or J — so a family of near-variants counts as one
biomarker feature. Connected components of the within-scope neighbour graph (single-linkage)
become the paratope motifs.

Neither half is reimplemented here: the edges come from :func:`vdjtools.motif.graph.edges`
(which delegates the fuzzy search to :func:`vdjmatch.cluster.overlap`, native ``seqtree``) and the
components from ``scipy.sparse.csgraph`` via :func:`vdjtools.motif.cluster.communities`. This
function is the biomarker-facing name for that pipeline and keeps its original signature.

NOTE: for *motif* discovery use :func:`vdjtools.motif.pipeline.discover` instead. It runs the
TCRnet prefilter first, which is what keeps the graph from chaining unrelated families together at
repertoire scale; this function clusters whatever it is given.

Scale: the unique clonotype keys are clustered **once** (not per subject). Partitioning by
V and/or J means the all-pairs search only ever runs within one gene group, and the native
call releases the GIL — so ~1M unique CDR3s are grouped in a handful of multi-threaded
passes.
"""
from __future__ import annotations

import polars as pl

from ..io.schema import JUNCTION_AA, J_CALL, V_CALL

def paratope_motifs(clonotypes: pl.DataFrame, *, scope: str = "1,0,0,1",
                   match_v: bool = True, match_j: bool = True,
                   threads: int = 0) -> pl.DataFrame:
    """Group unique clonotype keys into paratope motifs by CDR3 edit-scope neighbourhood.

    Two keys share a ``motif_id`` iff their ``junction_aa`` are within ``scope`` **and** they
    share a V call (when ``match_v``) and a J call (when ``match_j``). Grouping is
    single-linkage (connected components of the neighbour graph).

    Args:
        clonotypes: A clonotype frame; must carry ``junction_aa`` and, when the corresponding
            ``match_*`` flag is set, ``v_call`` / ``j_call``.
        scope: vdjmatch edit-distance scope ``"subs,ins,dels,total"`` (default one
            substitution, length-preserving). ``"0,0,0,0"`` reduces to exact grouping.
        match_v: Require the same ``v_call`` for two keys to be grouped.
        match_j: Require the same ``j_call`` for two keys to be grouped.
        threads: Worker threads for the native search (``0`` = all cores).

    Returns:
        The distinct grouping keys (``junction_aa`` plus ``v_call``/``j_call`` as applicable)
        with an added ``motif_id`` column (compact 0-based integer, singletons included).

    Raises:
        ImportError: If vdjmatch is not importable (it is a base dependency).
    """
    from ..motif.cluster import communities
    from ..motif.graph import edges

    group_cols = []
    if match_v and V_CALL in clonotypes.columns:
        group_cols.append(V_CALL)
    if match_j and J_CALL in clonotypes.columns:
        group_cols.append(J_CALL)

    uniq = (clonotypes.select([JUNCTION_AA, *group_cols])
            .drop_nulls(JUNCTION_AA)
            .unique(maintain_order=True))
    if uniq.is_empty():
        return uniq.with_columns(pl.Series("motif_id", [], dtype=pl.Int64))

    e = edges(uniq, scope=scope, match_v=match_v, match_j=match_j, threads=threads)
    labels = communities(e, uniq.height, method="components")
    return uniq.with_columns(pl.Series("motif_id", labels, dtype=pl.Int64))
