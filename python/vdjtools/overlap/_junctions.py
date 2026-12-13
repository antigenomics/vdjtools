"""Batched amino-acid junction matching for repertoire analyses."""
from __future__ import annotations

import polars as pl


def parse_edit_scope(spec: str) -> tuple[int, int, int, int]:
    """Parse one to four edit limits as (substitutions, insertions, deletions, total)."""
    parts = [int(x) for x in str(spec).split(",")]
    if len(parts) not in {1, 2, 3, 4} or any(p < 0 for p in parts):
        raise ValueError("scope needs 1 to 4 nonnegative integers")
    if len(parts) == 1:
        s = parts[0]
        return s, 0, 0, s
    if len(parts) == 2:
        s, t = parts
        return s, t, t, t
    if len(parts) == 3:
        s, idl, t = parts
        return s, idl, idl, t
    s, i, d, t = parts[:4]
    return s, i, d, t


def edit_search_params(scope, *, matrix=""):
    from seqtree import SearchParams

    substitutions, insertions, deletions, total = parse_edit_scope(scope)
    return SearchParams(
        max_subs=substitutions, max_ins=insertions, max_dels=deletions,
        max_total_edits=total, engine="seqtm", matrix=matrix,
    )


def junction_pairs(a: list[str], b: list[str] | None = None, scope: str = "1,0,0,1",
                   matrix=None, threads: int = 0) -> pl.DataFrame:
    """Find amino-acid junction pairs within an edit scope.

    Returns a long frame ``a_idx, a_cdr3, b_idx, b_cdr3, score, n_subs`` of all within-scope
    pairs. Within-set mode (``b is None``) drops the trivial self-pairs (i == j).
    """
    from seqtree import pairwise_batch

    within = b is None
    bb = a if within else b
    params = edit_search_params(scope, matrix=matrix or "")
    res = pairwise_batch(a, bb, params, "aa", threads)
    rows = [(i, h.ref_id, h.score, h.n_subs)
            for i, hl in enumerate(res) for h in hl if not (within and i == h.ref_id)]
    # Explicit dtypes: with zero hits, `rows` is empty and there is no data to infer a dtype
    # from, so a bare column-name schema silently produces Null-typed columns -- which then
    # fail to join against a_lookup/b_lookup's Int64 idx columns (SchemaError).
    hits = pl.DataFrame(rows, orient="row", schema={"a_idx": pl.Int64, "b_idx": pl.Int64,
                                                    "score": pl.Int64, "n_subs": pl.Int64})
    a_lookup = pl.DataFrame({"a_idx": range(len(a)), "a_cdr3": a},
                            schema={"a_idx": pl.Int64, "a_cdr3": pl.String})
    b_lookup = a_lookup.rename({"a_idx": "b_idx", "a_cdr3": "b_cdr3"}) if within \
        else pl.DataFrame({"b_idx": range(len(bb)), "b_cdr3": bb},
                          schema={"b_idx": pl.Int64, "b_cdr3": pl.String})
    return (hits.join(a_lookup, on="a_idx").join(b_lookup, on="b_idx")
            .select("a_idx", "a_cdr3", "b_idx", "b_cdr3", "score", "n_subs"))
