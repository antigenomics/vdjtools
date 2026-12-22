"""Clonal inference by likelihood ratio: does one ancestral junction explain both sequences?

Two sequences are clonally related when one recombination event produced both. The evidence for
that is a ratio of two marginal likelihoods over the ancestral junction ``a``, neither of which
guesses what ``a`` was:

.. math::

    \\Lambda(s_1, s_2) = \\frac{\\sum_a P_\\mathrm{gen}(a)\\,P(s_1 \\mid a, t_1)\\,P(s_2 \\mid a, t_2)}
                              {\\sum_a P_\\mathrm{gen}(a)\\,P(s_1 \\mid a, t_1)\\;
                               \\sum_a P_\\mathrm{gen}(a)\\,P(s_2 \\mid a, t_2)}

The numerator makes both sequences descend from one ancestor; the denominator lets each have its
own. Every term is :func:`~vdjtools.model.weighted.pgen_weighted` and nothing else: the joint is
that function applied to the **elementwise product** of the two sequences' emission matrices,
because ``prod_q W_1[q, a_q] W_2[q, a_q]`` is exactly the weight one shared ancestor earns.

Why this and not a distance. A junction threshold asks how far apart two sequences are; this asks
how surprising their agreement is under the model that generated them. Two sequences sharing a
junction the model makes readily are weak evidence, and the same agreement on a junction it makes
rarely is strong evidence -- a distance cannot tell those apart, and that is the whole reason a
fixed threshold loses recall as hypermutation rises.

The threshold is not fitted. Under the null :math:`E[\\Lambda] = 1`, so over the
:math:`N(N-1)/2` pairs of a repertoire, admitting a pair at
:math:`\\log \\Lambda > \\log\\frac{N(N-1)}{2} + \\log\\frac{1}{\\alpha}` bounds the expected
number of false links by :math:`\\alpha` by Markov's inequality. No prevalence is estimated and
nothing is calibrated on a benchmark -- see :func:`markov_threshold`.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

__all__ = [
    "lr_families",
    "markov_threshold",
    "junction_log_lr",
    "lr_pairs",
    "sequence_distances",
]


def markov_threshold(n_sequences: int, alpha: float = 0.05) -> float:
    """Natural-log :math:`\\Lambda` a pair must exceed, for at most ``alpha`` expected false links.

    Under the null the likelihood ratio has expectation 1, so Markov's inequality bounds the
    expected number of pairs above ``t`` by ``N(N-1)/(2 e^t)``. Setting that to ``alpha`` gives
    this threshold. It depends only on how many sequences were compared, which means it is a
    statement about the search, not about the cohort -- nothing here is fitted to data, and the
    bound holds whatever the true clonal structure is.
    """
    if n_sequences < 2:
        raise ValueError("a likelihood-ratio threshold needs at least two sequences to compare")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    return math.log(n_sequences * (n_sequences - 1) / 2.0) - math.log(alpha)


def sequence_distances(df: pl.DataFrame) -> pl.DataFrame:
    """Per-sequence V-region mutation frequency, as expected substitutions per site.

    One row per ``sequence_id`` with a ``distance`` column measured from that sequence's own
    alignment against its germline -- never a cohort constant standing in for a measurement, and
    never a default. A sequence with nothing callable gets a null, which the caller must handle;
    silently calling it zero would declare an unmutated sequence on no evidence.
    """
    from .mutations import profile

    tables = profile(df)
    opportunities = (
        tables["opportunities"].group_by("sequence_id").agg(pl.col("callable").sum())
    )
    mutations = tables["mutations"].group_by("sequence_id").len().rename({"len": "n_mutations"})
    return (
        opportunities.join(mutations, on="sequence_id", how="left")
        .with_columns(pl.col("n_mutations").fill_null(0))
        .with_columns(
            pl.when(pl.col("callable") > 0)
            .then(pl.col("n_mutations") / pl.col("callable"))
            .otherwise(None)
            .alias("distance")
        )
        .select("sequence_id", "n_mutations", "callable", "distance")
    )


def _weights(junctions, distances, kappa: float) -> list[np.ndarray]:
    from ..model.weighted import substitution_weights

    if len(junctions) != len(distances):
        raise ValueError("every junction needs its own distance")
    lengths = {len(j) for j in junctions}
    if len(lengths) != 1:
        raise ValueError(
            f"a shared ancestral junction needs one junction length; got {sorted(lengths)}. "
            "Bucket by length first, or use an indel-aware comparison."
        )
    out = []
    for junction, distance in zip(junctions, distances):
        if distance is None or not np.isfinite(distance):
            raise ValueError(
                "every sequence needs a measured distance; a null one has no admissible default"
            )
        out.append(substitution_weights(junction, float(distance), kappa))
    return out


def junction_log_lr(
    model,
    junction_a: str,
    junction_b: str,
    *,
    distance_a: float,
    distance_b: float,
    v: str | None = None,
    j: str | None = None,
    kappa: float = 1.0,
    stop_free: bool = True,
) -> float:
    """Natural log of the clonal-relatedness likelihood ratio for one pair of junctions.

    ``distance_a`` / ``distance_b`` are each sequence's own expected substitutions per site from
    the shared ancestor -- :func:`sequence_distances` measures them. ``v`` and ``j`` pin the
    ancestral recombination's gene calls; ``None`` marginalizes over all of them, which is the
    right choice when the two sequences disagree about their calls.

    Returns ``-inf`` when the model gives the pair no joint ancestor at all, which is a refusal
    to link rather than a small number.
    """
    from ..model.weighted import pgen_weighted

    weights = _weights([junction_a, junction_b], [distance_a, distance_b], kappa)
    joint = pgen_weighted(model, weights[0] * weights[1], v, j, stop_free=stop_free)
    marginals = [pgen_weighted(model, w, v, j, stop_free=stop_free) for w in weights]
    if joint <= 0.0:
        return -math.inf
    if min(marginals) <= 0.0:
        raise ValueError(
            "a pair with a positive joint ancestor cannot have a zero marginal; the model and "
            "the gene calls disagree about this junction"
        )
    return math.log(joint) - math.log(marginals[0]) - math.log(marginals[1])


def lr_pairs(
    model,
    junctions,
    distances,
    pairs,
    *,
    v: str | None = None,
    j: str | None = None,
    kappa: float = 1.0,
    stop_free: bool = True,
    threads: int = 0,
) -> np.ndarray:
    """Natural-log likelihood ratio for many pairs drawn from one equal-length bucket.

    ``pairs`` is a sequence of ``(i, k)`` index pairs into ``junctions``. The marginals are
    computed once per sequence and the joints once per pair, both through one batched call, so
    the cost is ``len(junctions) + len(pairs)`` weighted-Pgen evaluations rather than three per
    pair. The result is bitwise-identical to the per-pair loop at any ``threads``.
    """
    from ..model.weighted import pgen_weighted_batch

    weights = _weights(list(junctions), list(distances), kappa)
    index = [(int(a), int(b)) for a, b in pairs]
    marginals = np.asarray(
        pgen_weighted_batch(
            model, weights, None if v is None else [v] * len(weights),
            None if j is None else [j] * len(weights), stop_free=stop_free, threads=threads
        )
    )
    if not index:
        return np.empty(0, np.float64)
    joint_weights = [weights[a] * weights[b] for a, b in index]
    joints = np.asarray(
        pgen_weighted_batch(
            model, joint_weights, None if v is None else [v] * len(index),
            None if j is None else [j] * len(index), stop_free=stop_free, threads=threads
        )
    )
    with np.errstate(divide="ignore"):
        out = np.log(joints)
        for position, (a, b) in enumerate(index):
            out[position] -= math.log(marginals[a]) + math.log(marginals[b])
    return out


def lr_families(
    df: pl.DataFrame,
    model,
    *,
    key: str = "junction_nt",
    alpha: float = 0.05,
    bucket_by: tuple[str, ...] = ("v_call", "j_call"),
    distances: pl.DataFrame | None = None,
    screen: float = 0.5,
    kappa: float = 1.0,
    threads: int = 0,
    max_bucket: int = 20_000,
) -> pl.DataFrame:
    """Clonal families by likelihood ratio, with a threshold nobody fitted.

    Buckets on ``bucket_by`` plus junction length exactly as
    :func:`~vdjtools.lineage.families.clonal_families` does, scores every surviving within-bucket
    pair with :func:`junction_log_lr`, keeps the pairs above :func:`markov_threshold` for the
    whole frame, and takes connected components.

    ``screen`` is a declared admissible bound, not a decision rule: a pair differing in more than
    ``screen`` of its junction positions is never scored, because the likelihood ratio for such a
    pair is far below any threshold and scoring it would dominate the bill. It is recorded in the
    result's ``screen`` column so it travels with the numbers. Raising it costs time and can only
    add links; the default of half the junction is far above anything a real clone reaches.

    ``distances`` is the per-sequence table :func:`sequence_distances` returns. Omitted, it is
    measured from the frame's own alignments; a frame without them raises rather than standing a
    cohort constant in for the measurement.

    Returns the input frame with ``clone_id``, ``n_pairs_scored``, ``log_lr_threshold`` and
    ``screen`` columns.
    """
    from .families import _bucket_frame, _bucket_keys, _components, _pair_rows

    if not 0.0 < screen <= 1.0:
        raise ValueError("screen is a fraction of the junction length, in (0, 1]")
    frame = _bucket_frame(df, key, bucket_by)
    resolved_key = [c for c in frame.columns if c == key] or [key]
    key = resolved_key[0] if resolved_key[0] in frame.columns else key
    if distances is None:
        distances = sequence_distances(df)
    lookup = dict(zip(distances["sequence_id"], distances["distance"]))
    missing = [s for s in df["sequence_id"] if lookup.get(s) is None]
    if missing:
        raise ValueError(
            f"{len(missing)} sequences have no measured distance (e.g. {missing[0]!r}); "
            "a likelihood ratio has no admissible default for one"
        )
    threshold = markov_threshold(df.height, alpha)

    frame = frame.with_row_index("_row")
    labels = np.arange(frame.height)
    scored = 0
    edges_i: list[np.ndarray] = []
    edges_j: list[np.ndarray] = []
    for (_, bucket) in frame.group_by(_bucket_keys(bucket_by), maintain_order=True):
        if bucket.height < 2:
            continue
        if bucket.height > max_bucket:
            raise ValueError(
                f"bucket of {bucket.height} sequences exceeds max_bucket={max_bucket}; "
                "raise it deliberately, since the pair count is quadratic in this number"
            )
        junctions = bucket[key].to_list()
        rows = bucket["_row"].to_numpy()
        limit = int(screen * len(junctions[0]))
        ii, jj = _pair_rows(junctions, limit)
        if ii.size == 0:
            continue
        values = lr_pairs(
            model, junctions, [lookup[s] for s in bucket["sequence_id"]],
            list(zip(ii, jj)), kappa=kappa, threads=threads,
        )
        scored += int(ii.size)
        keep = values > threshold
        if keep.any():
            edges_i.append(rows[ii[keep]])
            edges_j.append(rows[jj[keep]])
    if edges_i:
        labels = _components(
            frame.height, np.concatenate(edges_i), np.concatenate(edges_j)
        )
    return df.with_columns(
        pl.Series("clone_id", labels),
        pl.lit(scored, dtype=pl.Int64).alias("n_pairs_scored"),
        pl.lit(threshold).alias("log_lr_threshold"),
        pl.lit(screen).alias("screen"),
    )
