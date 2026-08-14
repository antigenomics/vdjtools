"""The clonotype similarity graph — neighbour pairs within an edit scope.

A metaclonotype is a connected group in a graph whose nodes are clonotypes and whose edges join
CDR3s that are close enough to plausibly bind the same epitope. This module builds that edge list
and nothing else; grouping the edges into metaclonotypes is :mod:`vdjtools.motif.cluster`, and
the enrichment prefilter that keeps the graph sparse is :func:`vdjtools.overlap.tcrnet.tcrnet`.

The search is **not** reimplemented: it is delegated to :func:`vdjmatch.cluster.overlap` (native
``seqtree`` engine), exactly as :mod:`vdjtools.overlap.fuzzy` and
:mod:`vdjtools.biomarker.metaclonotype` do. What this module adds is the V/J partitioning and a
stable positional index, so an edge list can be handed straight to
``scipy.sparse.csgraph.connected_components``.

**Why partition by V and J.** Two CDR3s one substitution apart but rearranged from different V genes
present different germline-encoded contact residues, so joining them mixes binding modes. Measured
on 149,224 real Hamming-1 edges, neighbours are 23.5x enriched for sharing the same (V, J) over
chance -- so requiring the match discards little and buys a lot. Partitioning is also what makes the
search affordable: the all-pairs cost is quadratic within a partition, not across the sample.

NOTE: there is deliberately no ``same_length`` option. Under a substitution-only scope Hamming
distance is only defined between equal-length strings, so ``match_v/match_j`` partitioning already
yields length-matched edges; adding length to the partition key was measured to give a bitwise
identical edge set for 5x the wall-clock (5,825 tiny native calls against 688).
"""
from __future__ import annotations

import numpy as np
import polars as pl

from ..io.schema import JUNCTION_AA, J_CALL, V_CALL

#: Columns of the returned edge frame, in order.
EDGE_COLS = ("a_idx", "b_idx", "n_subs", "len_diff", "dist")


def _partition_keys(clonotypes: pl.DataFrame, match_v: bool, match_j: bool) -> list[str]:
    """The columns to partition the all-pairs search by (may be empty)."""
    keys = []
    if match_v and V_CALL in clonotypes.columns:
        keys.append(V_CALL)
    if match_j and J_CALL in clonotypes.columns:
        keys.append(J_CALL)
    return keys


def edges(clonotypes: pl.DataFrame, *, scope: str = "1,0,0,1",
          match_v: bool = True, match_j: bool = True,
          threads: int = 0) -> pl.DataFrame:
    """Neighbour pairs among a clonotype frame's ``junction_aa``, within an edit scope.

    Rows of ``clonotypes`` are the graph's nodes and ``a_idx`` / ``b_idx`` index them positionally,
    so the frame must not be reordered between this call and the clustering that consumes it. Each
    unordered pair appears once, with ``a_idx < b_idx``; self-pairs are dropped.

    Args:
        clonotypes: Node frame carrying ``junction_aa`` and, when the corresponding ``match_*``
            flag is set, ``v_call`` / ``j_call``. Rows with a null ``junction_aa`` never form edges.
        scope: vdjmatch edit scope ``"subs,ins,dels,total"``. ``"1,0,0,1"`` is Hamming-1
            (length-preserving), ``"1,1,1,1"`` is Levenshtein-1, ``"0,0,0,0"`` is exact.
        match_v: Require the same ``v_call`` for two nodes to be joined.
        match_j: Require the same ``j_call`` for two nodes to be joined.
        threads: Worker threads for the native search (``0`` = all cores).

    Returns:
        One row per edge with ``a_idx``/``b_idx`` (UInt32, positional into ``clonotypes``),
        ``n_subs`` (UInt32), ``len_diff`` (Int32, ``len(b) - len(a)``) and ``dist`` (Int32).

        WARNING: ``dist`` is the true edit distance only when the scope allows at most one total
        edit, where it is ``n_subs + |len_diff|``. At a wider scope it is **null**, because
        ``vdjmatch`` reports a substitution count and not an alignment; callers needing a metric
        there should run :func:`seqtree.distance.levenshtein` over the (already sparse) pair list.

    Raises:
        ImportError: If vdjmatch is not importable (it is a base dependency).
    """
    import vdjmatch.cluster as cluster

    if JUNCTION_AA not in clonotypes.columns:
        raise ValueError(f"clonotypes must carry {JUNCTION_AA!r}")

    keys = _partition_keys(clonotypes, match_v, match_j)
    work = clonotypes.select([JUNCTION_AA, *keys]).with_row_index("_idx")
    work = work.filter(pl.col(JUNCTION_AA).is_not_null())

    groups = work.partition_by(keys) if keys else ([work] if work.height else [])
    a_all: list[np.ndarray] = []
    b_all: list[np.ndarray] = []
    s_all: list[np.ndarray] = []
    d_all: list[np.ndarray] = []
    for sub in groups:
        seqs = sub[JUNCTION_AA].to_list()
        if len(seqs) < 2:
            continue
        idx = sub["_idx"].to_numpy()
        pairs = cluster.overlap(seqs, scope=scope, threads=threads)
        if not pairs.height:
            continue
        a = idx[pairs["a_idx"].to_numpy()]
        b = idx[pairs["b_idx"].to_numpy()]
        lens = np.fromiter((len(s) for s in seqs), dtype=np.int32, count=len(seqs))
        ld = lens[pairs["b_idx"].to_numpy()] - lens[pairs["a_idx"].to_numpy()]
        # vdjmatch returns the pair in both directions for a within-set search; canonicalise to
        # a_idx < b_idx and drop the duplicate. Doing it on the GLOBAL index keeps the frame
        # deduplicated even when a caller passes overlapping partitions.
        swap = a > b
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        ld = np.where(swap, -ld, ld)
        a_all.append(a); b_all.append(b)
        s_all.append(pairs["n_subs"].to_numpy().astype(np.uint32)); d_all.append(ld)

    if not a_all:
        return pl.DataFrame(schema={"a_idx": pl.UInt32, "b_idx": pl.UInt32, "n_subs": pl.UInt32,
                                    "len_diff": pl.Int32, "dist": pl.Int32})

    out = pl.DataFrame({
        "a_idx": np.concatenate(a_all).astype(np.uint32),
        "b_idx": np.concatenate(b_all).astype(np.uint32),
        "n_subs": np.concatenate(s_all),
        "len_diff": np.concatenate(d_all).astype(np.int32),
    }).unique(subset=["a_idx", "b_idx"], keep="first", maintain_order=True)

    total = _total_edits(scope)
    dist = ((pl.col("n_subs").cast(pl.Int32) + pl.col("len_diff").abs()) if total <= 1
            else pl.lit(None, dtype=pl.Int32))
    return out.with_columns(dist.alias("dist")).select(list(EDGE_COLS))


def _total_edits(scope: str) -> int:
    """The ``total`` field of a vdjmatch ``"subs,ins,dels,total"`` scope string."""
    parts = scope.split(",")
    if len(parts) != 4:
        raise ValueError(f"scope must be 'subs,ins,dels,total'; got {scope!r}")
    return int(parts[3])


def _demo() -> None:
    """Edges must be canonical, deduplicated, and respect the V/J partition."""
    df = pl.DataFrame({
        JUNCTION_AA: ["CASSLGQAYEQYF", "CASSLGQGYEQYF", "CASSLGQAYEQYF"[:-1],
                      "CASSLGQAYEQYF", "CASSPPPPPPPPF"],
        V_CALL: ["TRBV19", "TRBV19", "TRBV19", "TRBV5-1", "TRBV19"],
        J_CALL: ["TRBJ2-7"] * 5,
    })
    e = edges(df, scope="1,0,0,1")
    assert (e["a_idx"] < e["b_idx"]).all(), "edges are not canonical"
    assert e.height == e.unique(subset=["a_idx", "b_idx"]).height, "duplicate edges"
    pairs = set(zip(e["a_idx"].to_list(), e["b_idx"].to_list()))
    assert (0, 1) in pairs, "one substitution, same V/J -- must be an edge"
    assert (0, 3) not in pairs, "identical CDR3 but different V -- must NOT be an edge"
    assert (0, 2) not in pairs, "a deletion is outside a substitution-only scope"
    assert e["dist"].null_count() == 0 and set(e["dist"].to_list()) == {1}

    # Levenshtein-1 admits the deletion; the V partition still holds.
    lev = edges(df, scope="1,1,1,1")
    lpairs = set(zip(lev["a_idx"].to_list(), lev["b_idx"].to_list()))
    assert (0, 2) in lpairs, "Levenshtein-1 must join the deletion variant"
    assert (0, 3) not in lpairs, "V partition must survive the wider scope"
    assert lev.filter(pl.col("b_idx") == 2)["len_diff"].to_list() == [-1]

    # Dropping the V requirement joins the identical pair.
    free = edges(df, scope="1,0,0,1", match_v=False, match_j=False)
    assert (0, 3) in set(zip(free["a_idx"].to_list(), free["b_idx"].to_list()))

    # A wide scope reports no distance rather than a wrong one.
    wide = edges(df, scope="2,0,0,2")
    assert wide["dist"].null_count() == wide.height, "dist must be null above one total edit"

    assert edges(df.head(0), scope="1,0,0,1").height == 0
    print(f"graph: {e.height} hamming-1 edges, {lev.height} levenshtein-1 edges")


if __name__ == "__main__":
    _demo()
