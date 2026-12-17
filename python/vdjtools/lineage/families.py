"""Clonal families: which sequences descend from one rearrangement.

Two B cells are clonally related when their receptors came from the same V(D)J rearrangement in
the same ancestor, after which hypermutation drove them apart. The standard inference is a
**bucket and threshold**: sequences can only be related if they share a V gene, a J gene and a
junction length, so the comparison is confined to those buckets, and within a bucket two
sequences join when their junctions differ by less than some fraction of the junction's length.
Single linkage -- the connected components of that graph -- is the convention, and it is what
this does.

The bucketing is not an optimisation, it is the model: a different junction length means a
different rearrangement, so the comparison is not merely expensive but meaningless. That also
makes the whole thing exactly computable. Inside a bucket every junction has the same length, so
the distance is a Hamming distance over a rectangular matrix and no alignment is needed -- which
is why this is numpy rather than a call into the fuzzy-search engine the overlap code uses.

**Choosing the threshold is the part that matters, and it is not a constant.** It depends on the
locus, the sequencing depth and how closely related the donors' repertoires are.
:func:`distance_to_nearest` gives the distribution the choice is made from: within-bucket
nearest-neighbour distances are bimodal, with clonally related sequences in the near mode and
unrelated ones in the far mode, and the threshold belongs in the valley. A default is offered
and is a starting point, not a recommendation -- :func:`clonal_families` records the one it used
in its output so a table of families always says what produced it.

**Measured against published methods, 2026-12-17.** A simulated IGH repertoire of 29,968
sequences in 10,000 true clonal families, from an openly published clonal-inference benchmark
that ships each method's own inferred partition beside the simulation's ground truth, so every
method below was scored on identical input by the same code. Pairwise F1 against the true
partition (precision and recall are over sequence *pairs*, adjusted Rand agreed with F1 to four
decimals throughout):

=============================  ==========  ==========  ==========  ===============
method                         precision   recall      F1          clones inferred
=============================  ==========  ==========  ==========  ===============
published full method          0.9892      0.9872      **0.9882**  10,188
``clonal_families`` t = 0.12   0.9822      0.9919      **0.9870**  10,115
published likelihood method    0.9766      0.9977      **0.9870**  9,879
``clonal_families`` t = 0.15   0.9629      0.9992      0.9807      9,864
published CDR3-only method     0.9899      0.9063      0.9463      11,463
=============================  ==========  ==========  ==========  ===============

So bucket-and-threshold single linkage is not a weak baseline here: at t = 0.12 it is level with
the likelihood-based method to four decimal places and 0.0012 behind the best published result.

**Two things that comparison does not license.** First, t = 0.12 was chosen by scanning
thresholds against this benchmark's own truth, which the published methods did not get to do --
the honest like-for-like number is the untuned default at 0.15, which is 0.9807 and still above
the CDR3-only method. Second, this is one slice: one seed at one mutation frequency (0.05).
Methods separate at high mutation frequency, which is the regime adaptive-threshold methods
exist for, and nothing here measures that. Do not generalise the row above into "as good as
published methods" without running the other slices.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .trees import _distance_blocks, _matrix

#: Default junction-distance threshold, as a fraction of junction length. A starting point for
#: the valley of the bimodal distribution :func:`distance_to_nearest` draws, NOT a recommendation
#: -- the valley moves with locus, depth and cohort, which is why that function exists.
DEFAULT_THRESHOLD = 0.15

#: Columns that must be present to bucket at all.
REQUIRED = ("sequence_id", "junction_nt", "v_call", "j_call")

#: Added to the measured V-region mutation frequency by ``threshold="auto"``.
#:
#: **CALIBRATED, not derived.** Measured on 15 slices of a published simulation benchmark --
#: 5 mutation frequencies (0.01 to 0.30) x 3 seeds, ~30,000 IGH sequences and 10,000 true
#: families each -- as the gap between each frequency's best-scoring threshold and the
#: frequency itself: 0.04, 0.07, 0.08, 0.05, 0.05. It is one simulation study at one
#: repertoire size, so it is a starting point for a cohort rather than a constant of nature.
#: :func:`mutation_frequency` reports what your own data measures.
#:
#: Validated end to end on the same 15 slices: the measured frequency recovers the simulated
#: one (0.0098 / 0.0491 / 0.0983 / 0.1968 / 0.2950 against 0.01 / 0.05 / 0.10 / 0.20 / 0.30),
#: and ``threshold="auto"`` scores mean pairwise F1 0.9969 / 0.9886 / 0.9654 / 0.9101 / 0.8268
#: against a fixed 0.15's 0.9731 / 0.9839 / 0.9544 / 0.5307 / 0.2905. The offset is calibrated
#: on this benchmark, so that is a calibration curve and not an independent test of the
#: constant -- but auto also matches or beats the per-frequency BEST grid threshold
#: (-0.0009 to +0.0117), which the constant alone cannot explain, so the shape of the rule is
#: carrying it rather than the fit.
AUTO_OFFSET = 0.06

#: Range ``threshold="auto"`` is clamped to, being the span the calibration covers.
AUTO_BOUNDS = (0.05, 0.40)


def gene_of(call: pl.Expr) -> pl.Expr:
    """Gene name from an allele call: first of a comma list, allele suffix dropped."""
    return call.str.split(",").list.first().str.split("*").list.first()


def _resolve_key(df: pl.DataFrame, key: str) -> str:
    """The frame's own spelling of ``key``, through `io.read`'s AIRR alias table.

    A file read by :func:`~vdjtools.lineage.read_lineage` keeps the column names it came with,
    and the AIRR Rearrangement standard calls the nucleotide junction ``junction`` where this
    package's schema calls it ``junction_nt``. Demanding the internal name made the default
    argument wrong for standard AIRR input: the published example database carries ``junction``
    and nothing else, so `clonal_families` refused the very files it exists to read.

    The alias table is `io.read`'s, not a second copy. That module already decides what counts
    as a junction column, including the IMGT ``cdr3``/``cdr3_nt`` spellings whose anchors are
    excluded, and two tables disagreeing about that is a bug waiting for a file nobody has yet.
    """
    if key in df.columns:
        return key
    from ..io.read import _AIRR_ALIASES

    for canonical, spellings in _AIRR_ALIASES.items():
        if key == canonical or key in spellings:
            for name in spellings:
                if name in df.columns:
                    return name
    return key


def _bucket_frame(df: pl.DataFrame, key: str, bucket_by: tuple[str, ...]) -> pl.DataFrame:
    key = _resolve_key(df, key)
    missing = [c for c in (*REQUIRED[:1], key, *(b for b in bucket_by if b in REQUIRED))
               if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns {missing}; have {df.columns}")
    out = df.with_columns(pl.col(key).str.len_chars().cast(pl.Int64).alias("_len"))
    for col in bucket_by:
        if col in ("v_call", "j_call"):
            out = out.with_columns(gene_of(pl.col(col)).alias(f"_{col[0]}gene"))
        elif col not in out.columns:
            raise ValueError(f"bucket column {col!r} is not in the frame")
    return out


def _bucket_keys(bucket_by: tuple[str, ...]) -> list[str]:
    return [f"_{c[0]}gene" if c in ("v_call", "j_call") else c for c in bucket_by] + ["_len"]


def _pair_rows(seqs: list[str], max_mismatch: int, chunk: int = 256):
    """Indices of within-bucket pairs at or below ``max_mismatch`` substitutions.

    Chunked over rows rather than materialising the whole ``n x n x L`` comparison: the full
    array is the thing that makes a large bucket fail, and a chunk bounds it to ``chunk x n x L``
    whatever the bucket's size. Only the upper triangle is examined, so each pair is seen once.
    """
    if len(seqs) < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    ii, jj = [], []
    for start, _, d in _distance_blocks(_matrix(seqs), chunk):
        rows, cols = np.nonzero(d <= max_mismatch)
        rows = rows + start
        keep = rows < cols                      # upper triangle, drops self-pairs too
        ii.append(rows[keep]); jj.append(cols[keep])
    return np.concatenate(ii), np.concatenate(jj)


def _components(n: int, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if ii.size == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(ii.size, np.int8), (ii, jj)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def mutation_frequency(df: pl.DataFrame) -> float | None:
    """Pooled V-region mutation frequency: total mutations over total callable positions.

    Pooled rather than the mean of per-sequence rates, so a short or heavily masked sequence
    carries the weight its evidence earns instead of one vote. ``None`` when the frame has no
    alignment columns or nothing was callable -- which is a reason to ask the caller for a
    threshold, not to invent one.
    """
    if not {"sequence_alignment", "germline_alignment"} <= set(df.columns):
        return None
    from .mutations import profile
    tables = profile(df)
    callable_n = int(tables["opportunities"]["callable"].sum())
    if not callable_n:
        return None
    return tables["mutations"].height / callable_n


def auto_threshold(df: pl.DataFrame) -> float:
    """Junction threshold from the frame's own mutation frequency, ``mu + AUTO_OFFSET``.

    A fixed threshold is the single biggest thing wrong with bucket-and-threshold clustering,
    and it fails in one direction: as hypermutation rises, members of one family diverge past
    the cutoff and the family shatters. Measured on the benchmark behind :data:`AUTO_OFFSET`,
    a fixed 0.15 holds precision at 0.999 while recall falls from 1.00 to **0.17** between
    mutation frequencies 0.01 and 0.30 -- it never merges families wrongly, it just stops
    joining them. Scaling the threshold with the observed divergence is what keeps recall.

    Raises when the frequency cannot be measured. An automatic threshold that quietly falls
    back to a fixed one is the worst of both: it reports a number it did not measure, under a
    name that says it did.
    """
    mu = mutation_frequency(df)
    if mu is None:
        raise ValueError(
            "threshold='auto' needs sequence_alignment and germline_alignment to measure the "
            "mutation frequency, and this frame has no callable positions in them. Pass an "
            "explicit threshold, or use `lineage families --scan` to choose one")
    lo, hi = AUTO_BOUNDS
    return float(min(max(mu + AUTO_OFFSET, lo), hi))


def clonal_families(df: pl.DataFrame, *, key: str = "junction_nt",
                    threshold: float | str = DEFAULT_THRESHOLD,
                    bucket_by: tuple[str, ...] = ("v_call", "j_call"),
                    max_bucket: int = 50_000) -> pl.DataFrame:
    """Assign a ``clone_id`` to every row by bucket-and-threshold single linkage.

    Returns the input frame with ``clone_id`` added, plus ``clone_size`` and the
    ``junction_threshold`` actually applied in that row's bucket **in substitutions**, because
    a fractional threshold becomes a different integer in each length bucket and the integer is
    what decided the call.

    A row whose ``key`` or bucket columns are null gets a ``clone_id`` of its own and
    ``clone_size`` 1: it could not be compared, which is not the same as having been compared
    and found unrelated, and collapsing the two would quietly merge uncallable rows into one
    enormous family.

    ``threshold="auto"`` measures the frame's own mutation frequency and uses
    ``mu + AUTO_OFFSET``; see :func:`auto_threshold` for what that buys and what it rests on.
    """
    if threshold == "auto":
        threshold = auto_threshold(df)
    elif isinstance(threshold, str):
        raise ValueError(f"threshold is a fraction or 'auto', got {threshold!r}")
    if not 0 <= threshold < 1:
        raise ValueError(f"threshold is a fraction of junction length, got {threshold}")
    if df.height == 0:
        return df.with_columns(pl.lit(None, pl.String).alias("clone_id"),
                               pl.lit(None, pl.Int64).alias("clone_size"),
                               pl.lit(None, pl.Int64).alias("junction_threshold"))

    key = _resolve_key(df, key)
    work = _bucket_frame(df, key, bucket_by)
    keys = _bucket_keys(bucket_by)
    usable = pl.all_horizontal([pl.col(c).is_not_null() for c in (*keys, key)]) & (pl.col("_len") > 0)
    work = work.with_row_index("_row").with_columns(usable.alias("_usable"))

    clone = np.full(work.height, -1, dtype=np.int64)
    applied = np.zeros(work.height, dtype=np.int64)
    next_id = 0
    for (_, bucket) in work.filter("_usable").group_by(keys, maintain_order=True):
        rows = bucket["_row"].to_numpy()
        seqs = bucket[key].to_list()
        if len(rows) > max_bucket:
            raise ValueError(
                f"bucket of {len(rows)} sequences exceeds max_bucket={max_bucket}; the pairwise "
                "comparison is quadratic in bucket size. Raise max_bucket deliberately, or "
                "bucket more finely (add a donor or sample column to bucket_by).")
        max_mismatch = int(round(threshold * len(seqs[0])))
        ii, jj = _pair_rows(seqs, max_mismatch)
        labels = _components(len(rows), ii, jj)
        clone[rows] = labels + next_id
        applied[rows] = max_mismatch
        next_id += int(labels.max()) + 1 if labels.size else 0

    # Uncomparable rows become singletons of their own, never one shared bucket.
    lone = clone < 0
    clone[lone] = np.arange(next_id, next_id + int(lone.sum()))
    applied_col = np.where(lone, -1, applied)

    out = (work.with_columns(pl.Series("clone_id", [f"C{c}" for c in clone]),
                             pl.Series("junction_threshold", applied_col))
           .with_columns(pl.len().over("clone_id").alias("clone_size")))
    return out.drop([c for c in out.columns if c.startswith("_")])


def distance_to_nearest(df: pl.DataFrame, *, key: str = "junction_nt",
                        bucket_by: tuple[str, ...] = ("v_call", "j_call"),
                        normalise: bool = True) -> pl.DataFrame:
    """Nearest within-bucket neighbour distance for each sequence.

    This is the distribution a threshold is chosen from. It is bimodal when the data support
    clonal inference at all -- a near mode of clonally related neighbours and a far mode of
    unrelated ones -- and **a unimodal result means the threshold cannot be chosen from these
    data**, not that the valley is somewhere in the middle. Returned normalised by junction
    length by default so lengths are comparable; the raw substitution count is the alternative.

    A sequence alone in its bucket has no neighbour and gets a null distance, not an arbitrary
    large one: it is an absence of evidence rather than evidence of distance.
    """
    key = _resolve_key(df, key)
    work = _bucket_frame(df, key, bucket_by).with_row_index("_row")
    keys = _bucket_keys(bucket_by)
    nearest = np.full(work.height, np.nan)
    for (_, bucket) in work.group_by(keys, maintain_order=True):
        rows = bucket["_row"].to_numpy()
        seqs = [s for s in bucket[key].to_list() if s is not None]
        if len(seqs) != len(rows) or len(rows) < 2:
            continue
        m = _matrix(seqs)
        width = m.shape[1]
        for start, stop, block in _distance_blocks(m):
            d = block.astype(float)
            np.fill_diagonal(d[:, start:stop], np.inf)
            best = d.min(axis=1)
            nearest[rows[start:stop]] = best / width if normalise else best
    # NaN is not null in polars, and "no neighbour" must be a null: a NaN propagates silently
    # through a mean or a histogram while a null is skipped, so the two read differently in
    # exactly the summary this column exists to feed.
    return (work.with_columns(pl.Series("distance_to_nearest", nearest))
            .with_columns(pl.when(pl.col("distance_to_nearest").is_nan()
                                  | pl.col("distance_to_nearest").is_infinite())
                          .then(None).otherwise(pl.col("distance_to_nearest"))
                          .alias("distance_to_nearest"))
            .drop([c for c in work.columns if c.startswith("_")]))


def clone_germline(df: pl.DataFrame, *, clone_column: str = "clone_id",
                   germline_column: str = "germline_alignment") -> pl.DataFrame:
    """Give every clonal family one germline, so a tree can be built from it.

    Members of a clone descend from one rearrangement and therefore have one germline, but the
    per-sequence germline an aligner writes is built from that sequence's own V/D/J calls, and
    those vary within a real family -- an allele call flips on a few mutated reads, and the
    clone ends up with two germlines that differ at a handful of positions. This is the step
    that resolves that, and it is the only reason it exists: :func:`family_trees` refuses a
    family whose rows disagree about the germline, correctly, because picking one of several
    germlines is a decision about the data and not an implementation detail. **Without this
    function the documented path -- read, assign clones, build trees -- could refuse its own
    output, and the refusal blamed "upstream" when upstream was us.**

    The germline carried by the most rows wins, ties going to the lexicographically smallest so
    that the result does not depend on row order. Two columns record what happened:
    ``germline_variants`` is how many distinct germlines the family carried and
    ``germline_resolved`` whether this changed anything, so a family that needed resolving stays
    visible in the output rather than being quietly normalised.

    **Germlines of different lengths are refused by name.** The alignment columns are in
    register position by position, so substituting a germline of another length would silently
    shift every mutation call in those rows -- that is a real upstream problem, and the one case
    where the blame genuinely does lie there.
    """
    for col in (clone_column, germline_column):
        if col not in df.columns:
            raise ValueError(f"missing column {col!r}; have {df.columns}")
    chosen, variants = {}, {}
    for (key,), group in df.group_by(clone_column, maintain_order=True):
        germlines = [g for g in group[germline_column].to_list() if g]
        if not germlines:
            continue
        widths = {len(g) for g in germlines}
        if len(widths) != 1:
            raise ValueError(
                f"clone {key!r} has germlines of {len(widths)} different lengths "
                f"{sorted(widths)}; the alignment columns are in register position by position, "
                "so these rows cannot belong to one family as aligned")
        counts: dict[str, int] = {}
        for g in germlines:
            counts[g] = counts.get(g, 0) + 1
        chosen[key] = min(sorted(counts), key=lambda g: (-counts[g], g))
        variants[key] = len(counts)
    return df.with_columns(
        pl.col(clone_column).replace_strict(chosen, default=None).alias("_germ"),
        pl.col(clone_column).replace_strict(variants, default=None).alias("germline_variants"),
    ).with_columns(
        pl.when(pl.col("_germ").is_not_null()).then(pl.col("_germ"))
        .otherwise(pl.col(germline_column)).alias(germline_column),
        (pl.col("germline_variants") > 1).alias("germline_resolved"),
    ).drop("_germ")
